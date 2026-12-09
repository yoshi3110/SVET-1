package main

import (
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"time"
)

type DLState struct {
	mu      sync.Mutex
	Running bool   `json:"running"`
	Model   string `json:"model"`
	File    string `json:"file"`
	Done    int64  `json:"done"`
	Total   int64  `json:"total"`
	Error   string `json:"error"`
	Finish  bool   `json:"finished"`
}

func (d *DLState) snapshot() map[string]any {
	d.mu.Lock()
	defer d.mu.Unlock()
	return map[string]any{"running": d.Running, "model": d.Model, "file": d.File, "done": d.Done, "total": d.Total, "error": d.Error, "finished": d.Finish}
}

type progressWriter struct {
	w  io.Writer
	st *DLState
}

func (p *progressWriter) Write(b []byte) (int, error) {
	n, err := p.w.Write(b)
	p.st.mu.Lock()
	p.st.Done += int64(n)
	p.st.mu.Unlock()
	return n, err
}

// DownloadModel fetches a catalog model into dir, resuming partial files.
func DownloadModel(e *CatalogEntry, dir string, st *DLState) error {
	if err := os.MkdirAll(dir, 0755); err != nil {
		return err
	}
	client := &http.Client{Timeout: 0}
	optional := map[string]bool{}
	for _, f := range e.Optional {
		optional[f] = true
	}
	for _, name := range append(append([]string{}, e.Files...), e.Optional...) {
		dst := filepath.Join(dir, name)
		if fi, err := os.Stat(dst); err == nil && fi.Size() > 0 {
			continue
		}
		url := fmt.Sprintf("https://huggingface.co/%s/resolve/main/%s", e.Repo, name)
		part := dst + ".part"
		var have int64
		if fi, err := os.Stat(part); err == nil {
			have = fi.Size()
		}
		req, _ := http.NewRequest("GET", url, nil)
		req.Header.Set("User-Agent", "SVET-1/"+appVersion+" (+https://github.com/yoshi3110/SVET-1)")
		if have > 0 {
			req.Header.Set("Range", fmt.Sprintf("bytes=%d-", have))
		}
		logf("download: %s/%s", e.Repo, name)
		resp, err := client.Do(req)
		if err != nil {
			return err
		}
		if resp.StatusCode == http.StatusRequestedRangeNotSatisfiable {
			resp.Body.Close()
			os.Rename(part, dst)
			continue
		}
		if resp.StatusCode != 200 && resp.StatusCode != 206 {
			resp.Body.Close()
			if optional[name] {
				continue
			}
			return fmt.Errorf("%s: HTTP %d", name, resp.StatusCode)
		}
		flags := os.O_CREATE | os.O_WRONLY
		if resp.StatusCode == 206 {
			flags |= os.O_APPEND
		} else {
			flags |= os.O_TRUNC
			have = 0
		}
		f, err := os.OpenFile(part, flags, 0644)
		if err != nil {
			resp.Body.Close()
			return err
		}
		st.mu.Lock()
		st.File, st.Done, st.Total = name, have, have+resp.ContentLength
		st.mu.Unlock()
		start := time.Now()
		_, err = io.Copy(&progressWriter{f, st}, resp.Body)
		resp.Body.Close()
		f.Close()
		if err != nil {
			return err
		}
		if err := os.Rename(part, dst); err != nil {
			return err
		}
		logf("  done %s (%.1fs)", name, time.Since(start).Seconds())
	}
	return nil
}
