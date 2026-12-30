// SPDX-License-Identifier: MIT
// Access to this listener is limited by the deployment's Caddy and host policy.
package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

const config = "/config/radiance.yaml"
const home = "/opt/radiance"

// A deployment pins the entire file. Accept only the single loopback listener
// form used by the s1 profiles, even if a different file was mounted by hand.
func localConfig(b []byte) bool {
	const prefix = "server:\n  host: 127.0.0.1\n  port: 18081\n  no-cors: true\nmemory:\n"
	if !bytes.HasPrefix(b, []byte(prefix)) || len(b) > 65536 {
		return false
	}
	// Qwen4 pins one in-flight request. Accept that exact optional block
	// immediately before models. Other top-level directives still fail.
	const single = "\nscheduler:\n  max-in-flight: 1\nmodels:\n"
	body := strings.Replace(string(b[len(prefix):]), single, "\nmodels:\n", 1)
	models := false
	for _, line := range strings.Split(body, "\n") {
		if line == "models:" && !models {
			models = true
			continue
		}
		if line == "" {
			continue
		}
		if !strings.HasPrefix(line, "  ") || strings.ContainsAny(line, "\r\t\x00") {
			return false
		}
	}
	return models
}

func engine(check bool) *exec.Cmd {
	args := []string{"--inhibit-cache", "--library-path", home + "/runtime/lib:" + home + "/lib",
		home + "/bin/radiance", "--config", config}
	if check {
		args = append(args, "--check")
	}
	cmd := exec.Command(home+"/runtime/ld-linux-x86-64.so.2", args...)
	cmd.Env = []string{"PATH=/opt/radiance/bin:/usr/bin:/bin", "HOME=/tmp", "TMPDIR=/tmp",
		"XDG_CACHE_HOME=/tmp/.cache", "GPU_MAX_ALLOC_PERCENT=100", "GPU_MAX_HEAP_SIZE=100",
		"RADIANCE_HOME=/opt/radiance/share/radiance"}
	cmd.Dir = "/tmp"
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	return cmd
}

func serve(ctx context.Context, ln net.Listener, h http.Handler, cmd *exec.Cmd) error {
	defer ln.Close()
	if err := cmd.Start(); err != nil {
		return err
	}
	backend := make(chan error, 1)
	go func() { backend <- cmd.Wait() }()
	server := &http.Server{Handler: h, ReadHeaderTimeout: 8 * time.Second, ReadTimeout: 60 * time.Second,
		IdleTimeout: 75 * time.Second, MaxHeaderBytes: 32768}
	done := make(chan error, 1)
	go func() { done <- server.Serve(ln) }()
	var result error
	select {
	case <-ctx.Done():
		// Stop accepting immediately, then finish the requests already counted.
		drain, cancel := context.WithTimeout(context.Background(), 50*time.Second)
		result = server.Shutdown(drain)
		cancel()
	case err := <-backend:
		server.Close()
		return fmt.Errorf("unexpected backend exit: %v", err)
	case result = <-done:
	}
	server.Close()
	_ = cmd.Process.Signal(syscall.SIGTERM)
	select {
	case err := <-backend:
		var exit *exec.ExitError
		if errors.As(err, &exit) && exit.Sys().(syscall.WaitStatus).Signal() == syscall.SIGTERM {
			err = nil
		}
		return errors.Join(result, err)
	case <-time.After(20 * time.Second):
		_ = cmd.Process.Kill()
		<-backend
		return errors.New("backend did not drain")
	}
}

func run() error {
	check := len(os.Args) == 4 && os.Args[3] == "--check"
	if (!check && len(os.Args) != 3) || os.Args[1] != "--config" || os.Args[2] != config {
		return errors.New("usage: serve --config /config/radiance.yaml [--check]")
	}
	b, err := os.ReadFile(config)
	if err != nil || !localConfig(b) {
		return errors.New("expected pinned private listener configuration")
	}
	profile := os.Getenv("RAD_CHAT_DEFAULTS")
	if profile != "" && profile != "qwen38-fast" {
		return errors.New("unknown RAD_CHAT_DEFAULTS")
	}
	if check {
		return engine(true).Run()
	}
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	h := newGateway("http://127.0.0.1:18081", os.DirFS("/opt/hy41/ui"), profile == "qwen38-fast")
	ln, err := net.Listen("tcp4", "0.0.0.0:8000")
	if err != nil {
		return err
	}
	log.Printf("Radiance via loopback, chat profile %q", profile)
	return serve(ctx, ln, h, engine(false))
}

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}
