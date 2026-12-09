package main

import (
	"bufio"
	"context"
	"embed"
	"encoding/json"
	"flag"
	"fmt"
	"io/fs"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
)

//go:embed web
var embeddedWeb embed.FS

const appVersion = "1.1.0"
const appAuthor = "Yoshi3110 (LaboNijidra)"

func logf(format string, a ...any) {
	log.Printf(format, a...)
}

type App struct {
	baseDir string

	mu      sync.Mutex
	model   *Model
	tok     Tok
	chat    *ChatFormat
	loadErr string
	loading bool
	modelNm string
	dl      DLState
	cancel  context.CancelFunc
	frames  chan []byte
	genDone chan struct{}
	genID   int
}

var specialPat = regexp.MustCompile(`^<[^<>\s]+>$`)

func modelPresent(dir string) bool {
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		return false
	}
	_, e1 := os.Stat(filepath.Join(dir, "tokenizer.model"))
	_, e2 := os.Stat(filepath.Join(dir, "tokenizer.json"))
	if e1 != nil && e2 != nil {
		return false
	}
	st, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	return len(st) > 0
}

// listModels returns sub folders of model/ that look complete.
func (a *App) listModels() []string {
	ents, _ := os.ReadDir(filepath.Join(a.baseDir, "model"))
	out := []string{}
	for _, e := range ents {
		if e.IsDir() && modelPresent(filepath.Join(a.baseDir, "model", e.Name())) {
			out = append(out, e.Name())
		}
	}
	sort.Strings(out)
	return out
}

// loadTokenizer prefers tokenizer.model (SentencePiece), else tokenizer.json.
func loadTokenizer(dir string) (Tok, error) {
	if _, err := os.Stat(filepath.Join(dir, "tokenizer.model")); err == nil {
		tk, err := LoadTokenizer(filepath.Join(dir, "tokenizer.model"))
		if err != nil {
			return nil, err
		}
		for id, p := range tk.Pieces {
			if (p.Type == pieceControl || p.Type == pieceUserDefined) && specialPat.MatchString(p.Text) {
				tk.AddSpecial(p.Text, id)
			}
		}
		// tokens registered only on the transformers side (tokenizer_config.json)
		if b, e := os.ReadFile(filepath.Join(dir, "tokenizer_config.json")); e == nil {
			var tc struct {
				Added map[string]struct {
					Content string `json:"content"`
				} `json:"added_tokens_decoder"`
			}
			if json.Unmarshal(b, &tc) == nil {
				for k, v := range tc.Added {
					var id int
					if _, e := fmt.Sscan(k, &id); e == nil && specialPat.MatchString(v.Content) && id < len(tk.Pieces) {
						if tk.ID(v.Content) != id {
							tk.Pieces[id] = spPiece{Text: v.Content, Type: pieceControl}
							tk.pieceID[v.Content] = id
						}
						tk.AddSpecial(v.Content, id)
					}
				}
			}
		}
		return tk, nil
	}
	tk, err := LoadHFTokenizer(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		return nil, err
	}
	for _, w := range tk.Warnings {
		logf("tokenizer warning: %s", w)
	}
	return tk, nil
}

func (a *App) load(name string) {
	a.mu.Lock()
	if a.loading {
		a.mu.Unlock()
		return
	}
	a.loading = true
	a.loadErr = ""
	a.mu.Unlock()
	dir := filepath.Join(a.baseDir, "model", name)
	logf("loading model: %s", dir)
	t0 := time.Now()
	tk, err := loadTokenizer(dir)
	var m *Model
	if err == nil {
		m, err = LoadModel(dir)
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	a.loading = false
	if err != nil {
		a.loadErr = err.Error()
		logf("load failed: %v", err)
		return
	}
	if tk.Size() > m.LMHead.Rows() {
		logf("warning: tokenizer has %d tokens but the model outputs %d", tk.Size(), m.LMHead.Rows())
	}
	a.model, a.tok, a.modelNm = m, tk, name
	a.chat = DetectChat(tk, dir, m.Cfg, catalogForFolder(name))
	runtime.GC()
	logf("loaded in %.1fs: %d layers, hidden %d, vocab %d, chat format %s",
		time.Since(t0).Seconds(), m.Cfg.NumLayers, m.Cfg.HiddenSize, m.LMHead.Rows(), a.chat.Kind)
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	json.NewEncoder(w).Encode(v)
}

func (a *App) handleStatus(w http.ResponseWriter, r *http.Request) {
	a.mu.Lock()
	st := map[string]any{
		"version":  appVersion,
		"author":   appAuthor,
		"loaded":   a.model != nil,
		"loading":  a.loading,
		"loadErr":  a.loadErr,
		"model":    a.modelNm,
		"models":   a.listModels(),
		"download": a.dl.snapshot(),
		"catalog":  Catalog,
		"threads":  runtime.NumCPU(),
	}
	if a.model != nil {
		c := a.model.Cfg
		st["layers"] = c.NumLayers
		st["hidden"] = c.HiddenSize
		st["ffn"] = c.IntermediateSize
		st["vocab"] = a.model.LMHead.Rows()
		st["valuesPerToken"] = a.model.ValuesPerToken()
		st["chat"] = a.chat
	}
	a.mu.Unlock()
	writeJSON(w, st)
}

func (a *App) handleDownload(w http.ResponseWriter, r *http.Request) {
	entry := catalogByID(r.URL.Query().Get("id"))
	if entry == nil {
		entry = &Catalog[0]
	}
	a.dl.mu.Lock()
	if a.dl.Running {
		a.dl.mu.Unlock()
		writeJSON(w, map[string]any{"ok": true})
		return
	}
	a.dl.Running, a.dl.Error, a.dl.Finish, a.dl.Model = true, "", false, entry.ID
	a.dl.mu.Unlock()
	go func() {
		err := DownloadModel(entry, filepath.Join(a.baseDir, "model", entry.ID), &a.dl)
		a.dl.mu.Lock()
		a.dl.Running = false
		if err != nil {
			a.dl.Error = err.Error()
			logf("download failed: %v", err)
		} else {
			a.dl.Finish = true
		}
		a.dl.mu.Unlock()
		if err == nil {
			a.stopGen()
			a.mu.Lock()
			a.model, a.tok = nil, nil
			a.mu.Unlock()
			runtime.GC()
			a.load(entry.ID)
		}
	}()
	writeJSON(w, map[string]any{"ok": true})
}

func (a *App) handleLoad(w http.ResponseWriter, r *http.Request) {
	name := r.URL.Query().Get("name")
	ok := false
	for _, m := range a.listModels() {
		if m == name {
			ok = true
		}
	}
	if !ok {
		http.Error(w, "unknown model", 400)
		return
	}
	a.stopGen()
	a.mu.Lock()
	a.model, a.tok = nil, nil
	a.mu.Unlock()
	runtime.GC()
	go a.load(name)
	writeJSON(w, map[string]any{"ok": true})
}

func (a *App) stopGen() {
	a.mu.Lock()
	cancel, done := a.cancel, a.genDone
	a.cancel = nil
	a.mu.Unlock()
	if cancel != nil {
		cancel()
		<-done
	}
}

func (a *App) handleGenerate(w http.ResponseWriter, r *http.Request) {
	var req GenRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, err.Error(), 400)
		return
	}
	a.stopGen()
	a.mu.Lock()
	m, tk, cf := a.model, a.tok, a.chat
	if m == nil {
		a.mu.Unlock()
		http.Error(w, "model is not loaded", 409)
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	frames := make(chan []byte, 2) // compute at most a couple of tokens ahead
	done := make(chan struct{})
	a.genID++
	id := a.genID
	a.cancel, a.frames, a.genDone = cancel, frames, done
	a.mu.Unlock()
	go func() {
		defer close(done)
		Generate(ctx, m, tk, cf, req, frames)
	}()
	writeJSON(w, map[string]any{"id": id})
}

func (a *App) handleNext(w http.ResponseWriter, r *http.Request) {
	a.mu.Lock()
	frames := a.frames
	id := a.genID
	a.mu.Unlock()
	if frames == nil || fmt.Sprint(id) != r.URL.Query().Get("id") {
		w.WriteHeader(http.StatusNoContent)
		return
	}
	select {
	case b, ok := <-frames:
		if !ok {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		w.Header().Set("Content-Type", "application/octet-stream")
		w.Header().Set("Cache-Control", "no-store")
		w.Write(b)
	case <-r.Context().Done():
	}
}

func (a *App) handleStop(w http.ResponseWriter, r *http.Request) {
	a.stopGen()
	writeJSON(w, map[string]any{"ok": true})
}

func openBrowser(url string) {
	var cmd *exec.Cmd
	switch runtime.GOOS {
	case "windows":
		cmd = exec.Command("rundll32", "url.dll,FileProtocolHandler", url)
	case "darwin":
		cmd = exec.Command("open", url)
	default:
		cmd = exec.Command("xdg-open", url)
	}
	cmd.Start()
}

// -toktest <dir|file>: reads JSON strings from stdin, prints ids (used by tests)
func tokTest(path string) {
	var tk Tok
	var err error
	if fi, e := os.Stat(path); e == nil && fi.IsDir() {
		tk, err = loadTokenizer(path)
	} else if strings.HasSuffix(path, ".json") {
		tk, err = LoadHFTokenizer(path)
	} else {
		tk, err = LoadTokenizer(path)
	}
	if err != nil {
		fmt.Println("ERR", err)
		os.Exit(1)
	}
	plain := os.Getenv("SVET_PLAIN") == "1"
	sc := bufio.NewScanner(os.Stdin)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		var s string
		json.Unmarshal(sc.Bytes(), &s)
		var ids []int
		if sp, ok := tk.(*Tokenizer); ok && plain {
			ids = sp.EncodePlain(s)
		} else {
			ids = tk.Encode(s)
		}
		parts := make([]string, len(ids))
		var dec []byte
		for i, id := range ids {
			parts[i] = fmt.Sprint(id)
			dec = append(dec, tk.PieceBytes(id)...)
		}
		ds := string(dec)
		if tk.StripsLeadingSpace() {
			ds = strings.TrimPrefix(ds, " ")
		}
		dj, _ := json.Marshal(strings.ToValidUTF8(ds, "�"))
		fmt.Println(strings.Join(parts, " ") + "\t" + string(dj))
	}
}

// -pretest <tokenizer.json>: prints pre-tokenized pieces (used by tests)
func preTest(path string) {
	tk, err := LoadHFTokenizer(path)
	if err != nil {
		fmt.Println("ERR", err)
		os.Exit(1)
	}
	sc := bufio.NewScanner(os.Stdin)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		var s string
		json.Unmarshal(sc.Bytes(), &s)
		js, _ := json.Marshal(tk.PreTokenize(s))
		fmt.Println(string(js))
	}
}

// -modeltest <dir> -ids 1,2,3: prints logits of each position (used by tests)
func modelTest(dir, idsCSV string) {
	m, err := LoadModel(dir)
	if err != nil {
		fmt.Println("ERR", err)
		os.Exit(1)
	}
	var ids []int
	for _, s := range strings.Split(idsCSV, ",") {
		var v int
		fmt.Sscan(s, &v)
		ids = append(ids, v)
	}
	for p, id := range ids {
		tr := &Trace{}
		lg := m.Forward(id, p, tr)
		js, _ := json.Marshal(map[string]any{"logits": lg, "nvals": len(tr.Vals), "nsegs": len(tr.Segs)})
		fmt.Println(string(js))
	}
}

func main() {
	dirFlag := flag.String("dir", "", "base folder (default: folder of the executable)")
	port := flag.Int("port", 8765, "port")
	noBrowser := flag.Bool("nobrowser", false, "do not open the browser")
	tokT := flag.String("toktest", "", "")
	preT := flag.String("pretest", "", "")
	modT := flag.String("modeltest", "", "")
	idsF := flag.String("ids", "", "")
	flag.Parse()
	if *tokT != "" {
		tokTest(*tokT)
		return
	}
	if *preT != "" {
		preTest(*preT)
		return
	}
	if *modT != "" {
		modelTest(*modT, *idsF)
		return
	}
	log.SetFlags(log.Ltime)

	base := *dirFlag
	if base == "" {
		exe, _ := os.Executable()
		base = filepath.Dir(exe)
	}
	a := &App{baseDir: base}
	os.MkdirAll(filepath.Join(base, "model"), 0755)

	fmt.Println("============================================")
	fmt.Println("  СВЕТ-1 / SVET-1  v" + appVersion)
	fmt.Println("  LLM inference visualizer / 推論可視化計算機")
	fmt.Println("  (c) 2026 " + appAuthor + "  MIT License")
	fmt.Println("  Close this window to quit.")
	fmt.Println("  このウィンドウを閉じると終了します")
	fmt.Println("============================================")

	var webFS http.FileSystem
	if fi, err := os.Stat(filepath.Join(base, "web", "index.html")); err == nil && !fi.IsDir() {
		webFS = http.Dir(filepath.Join(base, "web"))
		logf("web files: %s", filepath.Join(base, "web"))
	} else {
		sub, _ := fs.Sub(embeddedWeb, "web")
		webFS = http.FS(sub)
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/api/status", a.handleStatus)
	mux.HandleFunc("/api/download", a.handleDownload)
	mux.HandleFunc("/api/load", a.handleLoad)
	mux.HandleFunc("/api/generate", a.handleGenerate)
	mux.HandleFunc("/api/next", a.handleNext)
	mux.HandleFunc("/api/stop", a.handleStop)
	fileSrv := http.FileServer(webFS)
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		fileSrv.ServeHTTP(w, r)
	})

	var ln net.Listener
	var err error
	p := *port
	for i := 0; i < 20; i++ {
		ln, err = net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", p+i))
		if err == nil {
			p = p + i
			break
		}
	}
	if err != nil {
		log.Fatal(err)
	}
	url := fmt.Sprintf("http://127.0.0.1:%d/", p)
	logf("listening on %s", url)

	if ms := a.listModels(); len(ms) > 0 {
		pick := ms[0]
		for _, m := range ms {
			if m == Catalog[0].ID {
				pick = m
			}
		}
		go a.load(pick)
	} else {
		logf("no model yet. Download one from the browser page.")
	}
	if !*noBrowser {
		go func() {
			time.Sleep(400 * time.Millisecond)
			openBrowser(url)
		}()
	}
	log.Fatal(http.Serve(ln, mux))
}
