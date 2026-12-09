package main

// A small backtracking regular expression engine with leftmost-first
// (Perl/Oniguruma style) semantics. Go's standard regexp package does not
// support look-ahead, which the pre-tokenizer patterns of GPT-style
// tokenizers rely on (e.g. `\s+(?!\S)`), so this implements just enough:
// alternation, groups (?:) (?i:) (?=) (?!), quantifiers * + ? {m,n} (greedy
// and lazy), character classes, \s \S \d \D \w \W \p{..} \P{..}, ^ $ and '.'.

import (
	"fmt"
	"unicode"
)

const (
	rxLit = iota
	rxKindClass
	rxAny
	rxConcat
	rxAlt
	rxRep
	rxLook
	rxBegin
	rxEnd
)

type rxNode struct {
	kind     int
	r        rune
	fold     bool
	cls      *rxClass
	subs     []*rxNode
	min, max int // max < 0: unbounded
	lazy     bool
	neg      bool
}

type rxClass struct {
	neg   bool
	items []func(rune) bool
}

func (c *rxClass) has(r rune) bool {
	for _, f := range c.items {
		if f(r) {
			return !c.neg
		}
	}
	return c.neg
}

type Regex struct {
	src  string
	root *rxNode
}

type rxParser struct {
	s    []rune
	i    int
	fold bool
}

func CompileRegex(src string) (*Regex, error) {
	p := &rxParser{s: []rune(src)}
	n, err := p.alt()
	if err != nil {
		return nil, err
	}
	if p.i < len(p.s) {
		return nil, fmt.Errorf("regex: unexpected %q at %d", p.s[p.i], p.i)
	}
	return &Regex{src: src, root: n}, nil
}

func (p *rxParser) peek() rune {
	if p.i < len(p.s) {
		return p.s[p.i]
	}
	return 0
}

func (p *rxParser) alt() (*rxNode, error) {
	var alts []*rxNode
	for {
		c, err := p.concat()
		if err != nil {
			return nil, err
		}
		alts = append(alts, c)
		if p.i < len(p.s) && p.s[p.i] == '|' {
			p.i++
			continue
		}
		break
	}
	if len(alts) == 1 {
		return alts[0], nil
	}
	return &rxNode{kind: rxAlt, subs: alts}, nil
}

func (p *rxParser) concat() (*rxNode, error) {
	var seq []*rxNode
	for p.i < len(p.s) && p.s[p.i] != '|' && p.s[p.i] != ')' {
		a, err := p.atom()
		if err != nil {
			return nil, err
		}
		if a == nil {
			continue
		}
		a, err = p.quant(a)
		if err != nil {
			return nil, err
		}
		seq = append(seq, a)
	}
	return &rxNode{kind: rxConcat, subs: seq}, nil
}

func (p *rxParser) quant(a *rxNode) (*rxNode, error) {
	for p.i < len(p.s) {
		min, max := -1, -1
		switch p.s[p.i] {
		case '*':
			min, max = 0, -1
			p.i++
		case '+':
			min, max = 1, -1
			p.i++
		case '?':
			min, max = 0, 1
			p.i++
		case '{':
			j := p.i + 1
			readInt := func() (int, bool) {
				st := j
				v := 0
				for j < len(p.s) && p.s[j] >= '0' && p.s[j] <= '9' {
					v = v*10 + int(p.s[j]-'0')
					j++
				}
				return v, j > st
			}
			lo, ok := readInt()
			if !ok {
				return a, nil // literal '{'
			}
			hi := lo
			if j < len(p.s) && p.s[j] == ',' {
				j++
				if v, ok2 := readInt(); ok2 {
					hi = v
				} else {
					hi = -1
				}
			}
			if j >= len(p.s) || p.s[j] != '}' {
				return a, nil
			}
			p.i = j + 1
			min, max = lo, hi
		default:
			return a, nil
		}
		n := &rxNode{kind: rxRep, subs: []*rxNode{a}, min: min, max: max}
		if p.i < len(p.s) && p.s[p.i] == '?' {
			n.lazy = true
			p.i++
		} else if p.i < len(p.s) && p.s[p.i] == '+' {
			p.i++ // possessive: treated as greedy (sufficient for tokenizer patterns)
		}
		a = n
	}
	return a, nil
}

func (p *rxParser) atom() (*rxNode, error) {
	c := p.s[p.i]
	switch c {
	case '(':
		p.i++
		saveFold := p.fold
		defer func() { p.fold = saveFold }()
		look, neg := false, false
		if p.peek() == '?' {
			p.i++
			switch p.peek() {
			case ':':
				p.i++
			case '=':
				p.i++
				look = true
			case '!':
				p.i++
				look, neg = true, true
			default:
				// flags like (?i:  or (?i)
				on := true
				for p.i < len(p.s) && p.s[p.i] != ':' && p.s[p.i] != ')' {
					switch p.s[p.i] {
					case 'i':
						p.fold = on
					case '-':
						on = false
					default:
						return nil, fmt.Errorf("regex: unsupported flag %q", p.s[p.i])
					}
					p.i++
				}
				if p.peek() == ')' { // (?i) applies to the rest of the enclosing group
					p.i++
					saveFold = p.fold
					return nil, nil
				}
				p.i++
			}
		}
		n, err := p.alt()
		if err != nil {
			return nil, err
		}
		if p.peek() != ')' {
			return nil, fmt.Errorf("regex: missing )")
		}
		p.i++
		if look {
			return &rxNode{kind: rxLook, subs: []*rxNode{n}, neg: neg}, nil
		}
		return n, nil
	case '[':
		return p.class()
	case '.':
		p.i++
		return &rxNode{kind: rxAny}, nil
	case '^':
		p.i++
		return &rxNode{kind: rxBegin}, nil
	case '$':
		p.i++
		return &rxNode{kind: rxEnd}, nil
	case '\\':
		p.i++
		f, r, err := p.escape()
		if err != nil {
			return nil, err
		}
		if f != nil {
			return &rxNode{kind: rxKindClass, cls: &rxClass{items: []func(rune) bool{f}}}, nil
		}
		return &rxNode{kind: rxLit, r: r, fold: p.fold}, nil
	}
	p.i++
	return &rxNode{kind: rxLit, r: c, fold: p.fold}, nil
}

func isWordRune(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsDigit(r) || unicode.Is(unicode.M, r) || unicode.Is(unicode.Pc, r)
}

// escape parses after a backslash. Returns a predicate for class escapes,
// otherwise a literal rune.
func (p *rxParser) escape() (func(rune) bool, rune, error) {
	if p.i >= len(p.s) {
		return nil, 0, fmt.Errorf("regex: trailing backslash")
	}
	c := p.s[p.i]
	p.i++
	not := func(f func(rune) bool) func(rune) bool { return func(r rune) bool { return !f(r) } }
	switch c {
	case 's':
		return unicode.IsSpace, 0, nil
	case 'S':
		return not(unicode.IsSpace), 0, nil
	case 'd':
		return unicode.IsDigit, 0, nil
	case 'D':
		return not(unicode.IsDigit), 0, nil
	case 'w':
		return isWordRune, 0, nil
	case 'W':
		return not(isWordRune), 0, nil
	case 'p', 'P':
		name := ""
		if p.peek() == '{' {
			p.i++
			for p.i < len(p.s) && p.s[p.i] != '}' {
				name += string(p.s[p.i])
				p.i++
			}
			p.i++
		} else if p.i < len(p.s) {
			name = string(p.s[p.i])
			p.i++
		}
		neg := c == 'P'
		if len(name) > 0 && name[0] == '^' {
			neg = !neg
			name = name[1:]
		}
		tab, ok := unicode.Categories[name]
		if !ok {
			tab, ok = unicode.Scripts[name]
		}
		if !ok {
			return nil, 0, fmt.Errorf("regex: unknown property %q", name)
		}
		f := func(r rune) bool { return unicode.Is(tab, r) }
		if neg {
			return not(f), 0, nil
		}
		return f, 0, nil
	case 'n':
		return nil, '\n', nil
	case 'r':
		return nil, '\r', nil
	case 't':
		return nil, '\t', nil
	case 'f':
		return nil, '\f', nil
	case 'v':
		return nil, '\v', nil
	case '0':
		return nil, 0, nil
	}
	return nil, c, nil
}

func (p *rxParser) class() (*rxNode, error) {
	p.i++ // [
	cls := &rxClass{}
	if p.peek() == '^' {
		cls.neg = true
		p.i++
	}
	first := true
	for p.i < len(p.s) && (p.s[p.i] != ']' || first) {
		first = false
		var lo rune
		if p.s[p.i] == '\\' {
			p.i++
			f, r, err := p.escape()
			if err != nil {
				return nil, err
			}
			if f != nil {
				cls.items = append(cls.items, f)
				continue
			}
			lo = r
		} else {
			lo = p.s[p.i]
			p.i++
		}
		hi := lo
		if p.i+1 < len(p.s) && p.s[p.i] == '-' && p.s[p.i+1] != ']' {
			p.i++
			if p.s[p.i] == '\\' {
				p.i++
				_, r, err := p.escape()
				if err != nil {
					return nil, err
				}
				hi = r
			} else {
				hi = p.s[p.i]
				p.i++
			}
		}
		a, b, fold := lo, hi, p.fold
		cls.items = append(cls.items, func(r rune) bool {
			if r >= a && r <= b {
				return true
			}
			if fold {
				for f := unicode.SimpleFold(r); f != r; f = unicode.SimpleFold(f) {
					if f >= a && f <= b {
						return true
					}
				}
			}
			return false
		})
	}
	if p.i >= len(p.s) {
		return nil, fmt.Errorf("regex: missing ]")
	}
	p.i++
	return &rxNode{kind: rxKindClass, cls: cls}, nil
}

func foldEq(a, b rune) bool {
	if a == b {
		return true
	}
	for f := unicode.SimpleFold(a); f != a; f = unicode.SimpleFold(f) {
		if f == b {
			return true
		}
	}
	return false
}

type rxMatcher struct {
	s []rune
}

func (m *rxMatcher) match(n *rxNode, pos int, k func(int) bool) bool {
	switch n.kind {
	case rxLit:
		if pos < len(m.s) && (m.s[pos] == n.r || (n.fold && foldEq(m.s[pos], n.r))) {
			return k(pos + 1)
		}
		return false
	case rxKindClass:
		if pos < len(m.s) && n.cls.has(m.s[pos]) {
			return k(pos + 1)
		}
		return false
	case rxAny:
		if pos < len(m.s) && m.s[pos] != '\n' {
			return k(pos + 1)
		}
		return false
	case rxBegin:
		return pos == 0 && k(pos)
	case rxEnd:
		return pos == len(m.s) && k(pos)
	case rxConcat:
		return m.seq(n.subs, 0, pos, k)
	case rxAlt:
		for _, a := range n.subs {
			if m.match(a, pos, k) {
				return true
			}
		}
		return false
	case rxLook:
		ok := m.match(n.subs[0], pos, func(int) bool { return true })
		if ok != n.neg {
			return k(pos)
		}
		return false
	case rxRep:
		return m.rep(n, 0, pos, k)
	}
	return false
}

func (m *rxMatcher) seq(subs []*rxNode, i, pos int, k func(int) bool) bool {
	if i == len(subs) {
		return k(pos)
	}
	return m.match(subs[i], pos, func(p int) bool { return m.seq(subs, i+1, p, k) })
}

func (m *rxMatcher) rep(n *rxNode, count, pos int, k func(int) bool) bool {
	more := func() bool {
		if n.max >= 0 && count >= n.max {
			return false
		}
		return m.match(n.subs[0], pos, func(p int) bool {
			if p == pos && count >= n.min {
				return false // zero-width iteration: stop
			}
			return m.rep(n, count+1, p, k)
		})
	}
	if count < n.min {
		return more()
	}
	if n.lazy {
		return k(pos) || more()
	}
	return more() || k(pos)
}

// FindAll returns [start,end) rune index pairs of successive non-overlapping matches.
func (re *Regex) FindAll(s []rune) [][2]int {
	m := &rxMatcher{s: s}
	var out [][2]int
	for pos := 0; pos < len(s); {
		end := -1
		m.match(re.root, pos, func(p int) bool { end = p; return true })
		if end > pos {
			out = append(out, [2]int{pos, end})
			pos = end
		} else {
			pos++
		}
	}
	return out
}
