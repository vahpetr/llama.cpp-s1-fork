// SPDX-License-Identifier: MIT
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os/exec"
	"strings"
	"testing"
	"testing/fstest"
	"time"
)

const chat = "/v1/chat/completions"

func fixture(t *testing.T, h http.HandlerFunc) *gateway {
	t.Helper()
	upstream := httptest.NewServer(h)
	t.Cleanup(upstream.Close)
	g := newGateway(upstream.URL, fstest.MapFS{"index.html": {Data: []byte("UI")}}, true)
	t.Cleanup(g.transport.CloseIdleConnections)
	return g
}
func response(g *gateway, method, path, body string) *httptest.ResponseRecorder {
	r := httptest.NewRequest(method, path, strings.NewReader(body))
	r.RemoteAddr = "127.0.0.1:4141"
	w := httptest.NewRecorder()
	g.ServeHTTP(w, r)
	return w
}
func TestOnlyPrivateConfiguration(t *testing.T) {
	good := "server:\n  host: 127.0.0.1\n  port: 18081\n  no-cors: true\nmemory:\n  host-mib: 8\nmodels:\n  demo:\n    model: /model.rad\n"
	if !localConfig([]byte(good)) || localConfig([]byte(good+"server:\n  host: 0.0.0.0\n")) ||
		localConfig([]byte(strings.ReplaceAll(good, "127.0.0.1", "0.0.0.0"))) {
		t.Fatal("listener")
	}
	const single = "scheduler:\n  max-in-flight: 1\n"
	with := strings.Replace(good, "models:", single+"models:", 1)
	if !localConfig([]byte(with)) {
		t.Fatal("single in-flight Qwen4 profile")
	}
	for _, bad := range []string{
		strings.Replace(with, "flight: 1", "flight: 2", 1),
		strings.Replace(with, single, single+single, 1),
		strings.Replace(with, single, single+"  other: 1\n", 1),
		good + single,
		with + "server:\n  host: 0.0.0.0\n",
	} {
		if localConfig([]byte(bad)) {
			t.Fatal("unexpected scheduler or listener")
		}
	}
}
func TestRoutes(t *testing.T) {
	g := fixture(t, func(w http.ResponseWriter, r *http.Request) { t.Errorf("unexpected upstream %s", r.URL.Path) })
	for _, p := range []string{"/dashboard", "/metrics", "/props/admin", "/slots", "/server_info", "/admin", "/tools", "/diagnostics",
		"/v1/load_lora_adapter", "/v1/chat/completions/control", "//api/radiance/idle", "http://127.0.0.1:18081/props",
		"/%70rops", "/a/../props", "/a%2f../props", "//props", "/api/radiance%2fidle", "/foo/", "/./"} {
		for _, m := range []string{"GET", "POST", "OPTIONS"} {
			if w := response(g, m, p, ""); w.Code != 404 {
				t.Errorf("%s %s => %d", m, p, w.Code)
			}
		}
	}
	for _, remote := range []string{"172.21.0.1:5000", "127.0.0.1:5000"} {
		r := httptest.NewRequest("GET", "/api/radiance/idle", nil)
		r.RemoteAddr = remote
		if strings.HasPrefix(remote, "127.") {
			r.Header.Set("X-Forwarded-For", "127.0.0.1")
		}
		w := httptest.NewRecorder()
		g.ServeHTTP(w, r)
		if w.Code != 404 {
			t.Error(remote)
		}
	}
	if w := response(g, "GET", "/", ""); w.Code != 200 || w.Body.String() != "UI" {
		t.Fatal(w)
	}
}
func TestPropsAndModels(t *testing.T) {
	g := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/props":
			fmt.Fprint(w, `{"model_path":"/model.rad","default_generation_settings":{"n_ctx":8192,"params":{"temperature":1}},"total_slots":1,"endpoint_metrics":true,"chat_template":"template"}`)
		case "/v1/models":
			fmt.Fprint(w, `{"data":[{"id":"flashnext","root":"/model.rad"}]}`)
		case "/health":
			fmt.Fprint(w, `{"status":"ok","debug":"/model.rad"}`)
		}
	})
	for p, want := range map[string]string{"/health": "ok", "/v1/models": "flashnext", "/props": "template"} {
		w := response(g, "GET", p, "")
		if w.Code != 200 || strings.Contains(w.Body.String(), "model.rad") || !strings.Contains(w.Body.String(), want) {
			t.Fatal(w.Body)
		}
	}
}
func TestProfile(t *testing.T) {
	for _, raw := range []string{`"reasoning_effort":"high"`, `"thinking":{"type":"enabled"}`, `"enable_thinking":true`, `"chat_template_kwargs":{"enable_thinking":true}`, `"chat_template":"custom"`} {
		b, err := defaults([]byte(`{"temperature":0.3,`+raw+"}"), true)
		if err != nil || !strings.Contains(string(b), raw) || !strings.Contains(string(b), `"temperature":0.3`) ||
			strings.Contains(string(b), "false") {
			t.Fatal(string(b), err)
		}
	}
	b, err := defaults([]byte(`{"tools":[{"integer":1234567890123456789}],"chat_template_kwargs":{"x":1}}`), true)
	if err != nil || string(b) != `{"chat_template_kwargs":{"enable_thinking":false,"x":1},"temperature":0,"tools":[{"integer":1234567890123456789}]}` {
		t.Fatal(string(b), err)
	}
	g := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		if string(b) != "{}" {
			t.Error("unexpected profile")
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, "{}")
	})
	g.fast = false
	if w := response(g, "POST", chat, "{}"); w.Code != 200 {
		t.Fatal(w.Code)
	}
}
func TestStream(t *testing.T) {
	first := "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0}]}}]}\n\n"
	rest := "data: {\"choices\":[{\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n"
	gate := make(chan bool, 1)
	g := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.RawQuery != "" || r.URL.Path != chat || r.Host == "client" {
			t.Error("URL leak")
		}
		for _, name := range []string{"Authorization", "Cookie", "X-Api-Key", "X-Forwarded-For", "Forwarded"} {
			if r.Header.Get(name) != "" {
				t.Error(name)
			}
		}
		var body fields
		if json.NewDecoder(r.Body).Decode(&body) != nil || string(body["tools"]) != `[{"type":"function"}]` || string(body["stream"]) != "true" {
			t.Error("tools")
		}
		w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
		w.Header().Set("Set-Cookie", "private")
		w.Header().Set("Access-Control-Allow-Origin", "*")
		fmt.Fprint(w, first)
		w.(http.Flusher).Flush()
		select {
		case <-gate:
		case <-time.After(2 * time.Second):
			t.Error("SSE buffered")
		}
		fmt.Fprint(w, rest)
	})
	srv := httptest.NewServer(g)
	defer srv.Close()
	req, _ := http.NewRequest("POST", srv.URL+chat+"?secret=2", strings.NewReader(`{"tools":[{"type":"function"}],"stream":true}`))
	req.Host = "client"
	for _, name := range []string{"Authorization", "Cookie", "X-Api-Key", "Forwarded", "X-Forwarded-For"} {
		req.Header.Set(name, "private")
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.Header.Get("Set-Cookie") != "" || resp.Header.Get("Access-Control-Allow-Origin") != "" {
		t.Fatal("upstream headers")
	}
	b := make([]byte, len(first))
	if _, err := io.ReadFull(resp.Body, b); err != nil || string(b) != first {
		t.Fatal(err, string(b))
	}
	if body := response(g, "GET", "/api/radiance/idle", "").Body.String(); !strings.Contains(body, `"active":1`) {
		t.Fatal(body)
	}
	gate <- true
	end, err := io.ReadAll(resp.Body)
	if err != nil || string(end) != rest || g.active.Load() != 0 || g.total.Load() != 1 {
		t.Fatal(err, string(end))
	}
}
func TestErrors(t *testing.T) {
	for _, status := range []int{302, 400, 503, 504} {
		g := fixture(t, func(w http.ResponseWriter, r *http.Request) {
			if status == 504 {
				time.Sleep(100 * time.Millisecond)
			}
			w.Header().Set("Location", "/dashboard")
			w.WriteHeader(status)
			fmt.Fprint(w, "private details")
		})
		if status == 504 {
			g.timeout = 20 * time.Millisecond
		}
		w := response(g, "POST", chat, "{}")
		if status == 302 {
			status = 502
		}
		if w.Code != status || w.Header().Get("Location") != "" || strings.Contains(w.Body.String(), "private") {
			t.Fatal(w.Code, w.Body)
		}
		if response(g, "POST", chat, "invalid").Code != 400 {
			t.Error("invalid JSON")
		}
	}
}
func TestDrain(t *testing.T) {
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	ready, finish := make(chan bool), make(chan bool)
	h := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { close(ready); <-finish; fmt.Fprint(w, "complete") })
	ctx, stop := context.WithCancel(context.Background())
	defer stop()
	done := make(chan error, 1)
	go func() { done <- serve(ctx, ln, h, exec.Command("/bin/sleep", "10")) }()
	got := make(chan string, 1)
	go func() {
		r, err := http.Get("http://" + ln.Addr().String() + "/")
		if err != nil {
			got <- "error"
			return
		}
		defer r.Body.Close()
		b, _ := io.ReadAll(r.Body)
		got <- string(b)
	}()
	select {
	case <-ready:
	case <-time.After(2 * time.Second):
		t.Fatal("start")
	}
	stop()
	select {
	case <-done:
		t.Fatal("premature exit")
	case <-time.After(30 * time.Millisecond):
	}
	close(finish)
	if <-got != "complete" {
		t.Error("incomplete response")
	}
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	ln, err = net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	if serve(context.Background(), ln, h, exec.Command("/bin/true")) == nil {
		t.Error("unexpected backend exit")
	}
}
