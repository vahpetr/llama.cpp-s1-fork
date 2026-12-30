// SPDX-License-Identifier: MIT
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"io/fs"
	"net"
	"net/http"
	"strings"
	"sync/atomic"
	"time"
)

type gateway struct {
	base          string
	ui            fs.FS
	fast          bool
	transport     *http.Transport
	active, total atomic.Int64
	timeout       time.Duration
}

func newGateway(base string, ui fs.FS, fast bool) *gateway {
	return &gateway{base: base, ui: ui, fast: fast, timeout: 30 * time.Minute,
		transport: &http.Transport{DialContext: (&net.Dialer{Timeout: 2 * time.Second}).DialContext,
			DisableCompression: true, IdleConnTimeout: 60 * time.Second, ResponseHeaderTimeout: 10 * time.Minute}}
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func fail(w http.ResponseWriter, code int) {
	writeJSON(w, code, map[string]any{"error": map[string]any{"code": code, "message": http.StatusText(code)}})
}

func (g *gateway) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Cache-Control", "no-store")
	path := r.URL.Path
	if r.URL.IsAbs() || r.URL.Host != "" || r.URL.EscapedPath() != path || strings.Contains(path, "\\") ||
		!strings.HasPrefix(path, "/") || (path != "/" && !fs.ValidPath(path[1:])) {
		fail(w, 404)
		return
	}
	switch {
	case r.Method == "GET" && path == "/api/radiance/idle":
		host, _, _ := net.SplitHostPort(r.RemoteAddr)
		if !net.ParseIP(host).IsLoopback() || r.Header.Get("Forwarded") != "" || r.Header.Get("X-Forwarded-For") != "" {
			fail(w, 404)
			return
		}
		writeJSON(w, 200, map[string]int64{"active": g.active.Load(), "pending": 0, "total": g.total.Load()})
	case r.Method == "GET" && (path == "/health" || path == "/props" || path == "/v1/models"):
		g.forward(w, r, nil)
	case r.Method == "POST" && (path == "/v1/chat/completions" || path == "/tokenize" || path == "/apply-template"):
		g.active.Add(1)
		defer g.active.Add(-1)
		g.total.Add(1)
		b, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 32<<20))
		if err != nil {
			fail(w, 413)
			return
		}
		if g.fast && path != "/tokenize" {
			b, err = defaults(b, path == "/v1/chat/completions")
			if err != nil {
				fail(w, 400)
				return
			}
		}
		g.forward(w, r, b)
	case r.Method == "GET" || r.Method == "HEAD":
		// Only files baked into the immutable v83 UI. No SPA fallback or directory listings.
		name := path[1:]
		if name == "" {
			name = "index.html"
		}
		f, err := g.ui.Open(name)
		if err != nil {
			fail(w, 404)
			return
		}
		defer f.Close()
		info, err := f.Stat()
		rs, ok := f.(io.ReadSeeker)
		if err != nil || !ok || !info.Mode().IsRegular() {
			fail(w, 404)
			return
		}
		if strings.HasPrefix(name, "_app/immutable/") {
			w.Header().Set("Cache-Control", "public, max-age=31536000, immutable")
		}
		http.ServeContent(w, r, name, info.ModTime(), rs)
	default:
		fail(w, 404)
	}
}

type fields map[string]json.RawMessage

func hints(m fields) bool {
	for _, k := range []string{"enable_thinking", "thinking", "reasoning", "reasoning_effort", "preserve_thinking",
		"thinking_token_budget", "thinking_budget", "thinking_budget_tokens", "reasoning_budget", "reasoning_budget_tokens"} {
		if _, ok := m[k]; ok {
			return true
		}
	}
	return false
}

// Only the explicit fast profile supplies defaults. RawMessage keeps tool
// arguments, client sampling choices and opaque fields out of float conversion.
func defaults(b []byte, chat bool) ([]byte, error) {
	var m fields
	if json.Unmarshal(b, &m) != nil || m == nil {
		return nil, errors.New("expected JSON object")
	}
	if chat && m["temperature"] == nil {
		m["temperature"] = json.RawMessage("0")
	}
	if !hints(m) && m["chat_template"] == nil {
		kw := fields{}
		if raw := m["chat_template_kwargs"]; raw != nil {
			if json.Unmarshal(raw, &kw) != nil || kw == nil {
				return json.Marshal(m)
			}
		}
		if !hints(kw) {
			kw["enable_thinking"] = json.RawMessage("false")
			m["chat_template_kwargs"], _ = json.Marshal(kw)
		}
	}
	return json.Marshal(m)
}

func pick(m fields, names string) fields {
	out := fields{}
	for _, k := range strings.Fields(names) {
		if v, ok := m[k]; ok {
			out[k] = v
		}
	}
	return out
}

func (g *gateway) metadata(w http.ResponseWriter, path string, body io.Reader) {
	var m fields
	b, err := io.ReadAll(io.LimitReader(body, 2<<20))
	if err != nil || json.Unmarshal(b, &m) != nil || m == nil {
		fail(w, 502)
		return
	}
	switch path {
	case "/health":
		if string(m["status"]) != `"ok"` {
			fail(w, 503)
			return
		}
		writeJSON(w, 200, map[string]string{"status": "ok"})
	case "/props":
		p := pick(m, "default_generation_settings total_slots model_alias modalities chat_template chat_template_caps bos_token eos_token build_info role is_sleeping")
		var settings, params fields
		if json.Unmarshal(p["default_generation_settings"], &settings) != nil || settings["n_ctx"] == nil {
			fail(w, 502)
			return
		}
		if g.fast && json.Unmarshal(settings["params"], &params) == nil && params != nil {
			params["temperature"] = json.RawMessage("0")
			settings["params"], _ = json.Marshal(params)
			p["default_generation_settings"], _ = json.Marshal(settings)
		}
		for _, k := range []string{"endpoint_slots", "endpoint_props", "endpoint_metrics"} {
			p[k] = json.RawMessage("false")
		}
		p["ui"] = json.RawMessage("true")
		writeJSON(w, 200, p)
	case "/v1/models":
		var data []fields
		if json.Unmarshal(m["data"], &data) != nil || len(data) == 0 {
			fail(w, 503)
			return
		}
		for i, v := range data {
			data[i] = pick(v, "id object created owned_by parent max_model_len capabilities")
		}
		writeJSON(w, 200, map[string]any{"object": "list", "data": data})
	}
}

// One flush per read from the backend, without reassembling or parsing SSE.
type stream struct{ http.ResponseWriter }

func (s stream) Write(b []byte) (int, error) {
	n, err := s.ResponseWriter.Write(b)
	if err == nil {
		err = http.NewResponseController(s.ResponseWriter).Flush()
	}
	return n, err
}

func (g *gateway) forward(w http.ResponseWriter, r *http.Request, b []byte) {
	path := r.URL.Path
	timeout := g.timeout
	if r.Method == "GET" {
		timeout = 5 * time.Second
	}
	ctx, cancel := context.WithTimeout(r.Context(), timeout)
	defer cancel()
	// New request with a fixed origin and exact route. No redirects, queries,
	// Basic credentials, cookies, forwarding headers or caller-supplied Host.
	req, err := http.NewRequestWithContext(ctx, r.Method, g.base+path, bytes.NewReader(b))
	if err != nil {
		fail(w, 500)
		return
	}
	if r.Method == "POST" {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := g.transport.RoundTrip(req)
	if err != nil {
		var timeout net.Error
		if path == "/health" {
			fail(w, 503)
		} else if errors.As(err, &timeout) && timeout.Timeout() {
			fail(w, 504)
		} else {
			fail(w, 502)
		}
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		code := resp.StatusCode
		if code < 400 || code >= 600 {
			code = 502
		}
		if path == "/health" {
			code = 503
		}
		fail(w, code)
		return
	}
	if r.Method == "GET" {
		g.metadata(w, path, resp.Body)
		return
	}
	media, _, _ := strings.Cut(resp.Header.Get("Content-Type"), ";")
	var dst io.Writer = w
	switch strings.TrimSpace(media) {
	case "text/event-stream":
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("X-Accel-Buffering", "no")
		dst = stream{w}
	case "application/json":
		w.Header().Set("Content-Type", "application/json")
	default:
		fail(w, 502)
		return
	}
	if _, err := io.Copy(dst, resp.Body); err != nil {
		panic(http.ErrAbortHandler)
	}
}
