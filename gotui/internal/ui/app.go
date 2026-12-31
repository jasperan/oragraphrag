// Package ui holds the interactive front-ends for the OraGraphRAG CLI.
//
// There are two, because huh's accessible mode is implemented in Form.Run and
// is bypassed entirely when a form is embedded in a Bubble Tea program:
//
//   - app.go        the Bubble Tea TUI, used when a human is at a terminal and
//     ACCESSIBLE is unset
//   - accessible.go the sequential driver, used when ACCESSIBLE is set, which
//     runs each form standalone so a screen reader gets plain prompts
//
// Both build their arguments through the same pure ogr package, so either user
// gets byte-identical CLI invocations.
package ui

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"charm.land/bubbles/v2/spinner"
	"charm.land/bubbles/v2/viewport"
	tea "charm.land/bubbletea/v2"
	"charm.land/huh/v2"
	"charm.land/lipgloss/v2"
	"github.com/charmbracelet/x/ansi"

	"github.com/jasperan/oragraphrag/gotui/internal/ogr"
)

// screen is which pane the TUI is showing.
type screen int

const (
	screenMenu screen = iota
	screenWizard
	screenCommand
	screenRunning
	screenOutput
	screenLoading
)

// Messages.
type (
	streamLineMsg ogr.Line
	streamDoneMsg struct{ err error }
	sourcesMsg    struct {
		ids []string
		err error
	}
)

// Model is the root Bubble Tea model.
type Model struct {
	runner ogr.Runner
	conn   ogr.Connection
	// connOK is false when no credentials are known, so the wizard runs first.
	connOK bool
	// storePath is where Remember writes, empty when unavailable.
	storePath string
	// storeLoaded records whether conn came from the 0600 store, which decides
	// whether the wizard may prefill the password field.
	storeLoaded bool
	// connNote is a non-fatal caveat to display, e.g. loose file permissions.
	connNote string

	width, height int
	scr           screen

	// form is the active form; exactly one screen owns it at a time.
	form        *huh.Form
	verb        string
	chosen      *string // where the open menu writes the selected verb
	pendingVerb string
	answers     *commandAnswers
	connAnswers *connectionAnswers

	spinner spinner.Model
	output  viewport.Model
	lines   []string

	invocation string
	runErr     error
	started    time.Time
	stopped    bool
	sawError   bool
	quitting   bool

	// stream carries subprocess output; done reports termination.
	stream chan ogr.Line
	done   chan error
	// cancel stops the subprocess that is running, and exited closes once it is gone.
	cancel context.CancelFunc
	exited chan struct{}
}

// New builds the root model and arms the first screen.
//
// The arming happens here rather than in Init because Init has a value receiver
// and bubbletea only reads its returned command: a model that armed itself in
// Init would render an empty view for the first frame.
func New(runner ogr.Runner, conn ogr.Connection, connOK bool, storePath string, storeLoaded bool, note string) Model {
	sp := spinner.New()
	sp.Spinner = spinner.Dot
	sp.Style = titleStyle

	m := Model{
		runner:      runner,
		conn:        conn,
		connOK:      connOK,
		storePath:   storePath,
		storeLoaded: storeLoaded,
		connNote:    note,
		width:       80,
		// Until the first resize message. huh shrinks fields to fit but never grows them back.
		height:  100,
		spinner: sp,
		output:  viewport.New(),
	}
	m.output.SetWidth(76)
	m.output.SetHeight(17)
	m.output.SoftWrap = true

	if !connOK {
		f, answers := newConnectionWizard(conn, storePath, storeLoaded)
		m.applySize(f)
		m.form, m.connAnswers, m.scr = f, answers, screenWizard
	} else {
		f, chosen := newCommandMenu()
		m.applySize(f)
		m.form, m.chosen, m.scr = f, chosen, screenMenu
	}
	return m
}

func (m Model) Init() tea.Cmd {
	if m.form == nil {
		return nil
	}
	return m.form.Init()
}

// WithCommandForm opens one command's form directly, skipping the dashboard.
//
// It is the interactive counterpart of --command: the same verb, but with the
// form in front of it. Unknown verbs are ignored, because Validate rejects them
// when the form is submitted.
func (m Model) WithCommandForm(verb string) Model {
	if !m.connOK {
		// The wizard must still run first: a form with no credentials would
		// fail on the first database call with an opaque ORA error.
		return m
	}
	known := false
	for _, v := range verbs() {
		if v.Verb == verb {
			known = true
			break
		}
	}
	if !known {
		return m
	}

	f, answers := newCommandForm(verb, nil)
	m.applySize(f)
	m.form, m.verb, m.answers, m.scr = f, verb, answers, screenCommand
	return m
}

// startMenu opens the command dashboard.
func (m *Model) startMenu() tea.Cmd {
	f, chosen := newCommandMenu()
	m.applySize(f)
	m.form = f
	m.chosen = chosen
	m.scr = screenMenu
	return f.Init()
}

func (m *Model) startWizard() tea.Cmd {
	f, answers := newConnectionWizard(m.conn, m.storePath, m.storeLoaded)
	m.applySize(f)
	m.form = f
	m.connAnswers = answers
	m.scr = screenWizard
	return f.Init()
}

func (m *Model) startCommand(verb string, sources []string) tea.Cmd {
	f, answers := newCommandForm(verb, sources)
	m.applySize(f)
	m.form = f
	m.verb = verb
	m.answers = answers
	m.scr = screenCommand
	return f.Init()
}

// applySize keeps a form inside the pane it is drawn into.
func (m *Model) applySize(f *huh.Form) {
	if f == nil {
		return
	}
	// A height is an upper bound here: huh takes only what the fields need, so the key
	// help stays next to them instead of at the bottom of a tall terminal.
	f.WithWidth(maxInt(20, m.width-4))
	f.Update(tea.WindowSizeMsg{Width: m.width, Height: maxInt(6, m.height-5)})
}

// Update is the single message pump. While a form is open the form sees every
// message, so its own key handling stays authoritative.
func (m Model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width, m.height = msg.Width, msg.Height
		m.output.SetWidth(maxInt(20, msg.Width-4))
		m.output.SetHeight(maxInt(4, msg.Height-7))
		m.applySize(m.form)
		return m, nil

	case tea.KeyPressMsg:
		if msg.String() == "ctrl+c" {
			m.quitting = true
			return m, m.stopThenQuit()
		}

	case sourcesMsg:
		if m.scr != screenLoading {
			return m, nil // esc already opened the form without suggestions
		}
		// Suggestions are a convenience: an unreachable database degrades the
		// field to free text rather than blocking the form.
		if msg.err != nil {
			return m, m.startCommand(m.pendingVerb, nil)
		}
		return m, m.startCommand(m.pendingVerb, msg.ids)
	}

	if m.form != nil {
		return m.updateForm(msg)
	}
	switch m.scr {
	case screenRunning:
		return m.updateRunning(msg)
	case screenOutput:
		return m.updateOutput(msg)
	case screenLoading:
		return m.updateLoading(msg)
	}
	return m, nil
}

// stopThenQuit ends the subprocess before the program. It runs in its own process group,
// so quitting alone would leave an ingest writing to the database with nobody watching.
func (m *Model) stopThenQuit() tea.Cmd {
	if m.cancel == nil {
		return tea.Quit
	}
	cancel, exited := m.cancel, m.exited
	return func() tea.Msg {
		cancel()
		select {
		case <-exited:
		case <-time.After(5 * time.Second):
		}
		return tea.QuitMsg{}
	}
}

// updateLoading waits for the source ids. They are only suggestions, so esc skips them.
func (m Model) updateLoading(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.KeyPressMsg:
		if msg.String() == "esc" {
			m.cancel()
			return m, m.startCommand(m.pendingVerb, nil)
		}
	case spinner.TickMsg:
		var cmd tea.Cmd
		m.spinner, cmd = m.spinner.Update(msg)
		return m, cmd
	}
	return m, nil
}

// updateForm drives the active form and reacts to its terminal states.
func (m Model) updateForm(msg tea.Msg) (tea.Model, tea.Cmd) {
	if key, ok := msg.(tea.KeyPressMsg); ok {
		switch {
		case key.String() == "esc" && m.filtering():
			// huh clears the filter.
		case key.String() == "esc":
			// esc backs out to the menu; from the menu, or from the first wizard, there
			// is nothing behind it, so it quits.
			if m.scr == screenCommand || (m.scr == screenWizard && m.connOK) {
				return m, m.startMenu()
			}
			m.quitting = true
			return m, tea.Quit
		case key.String() == "ctrl+e" && m.scr == screenMenu:
			return m, m.startWizard()
		}
	}

	updated, cmd := m.form.Update(msg)
	if f, ok := updated.(*huh.Form); ok {
		m.form = f
	}

	switch m.form.State {
	case huh.StateCompleted:
		return m.finishForm()
	case huh.StateAborted:
		m.quitting = true
		return m, tea.Quit
	}
	return m, cmd
}

// filtering reports whether the focused field is a list being filtered.
func (m Model) filtering() bool {
	f, ok := m.form.GetFocusedField().(interface{ GetFiltering() bool })
	return ok && f.GetFiltering()
}

// finishForm acts on the answers a form collected.
func (m Model) finishForm() (tea.Model, tea.Cmd) {
	switch m.scr {
	case screenWizard:
		conn, err := m.connAnswers.connection()
		if err != nil {
			m.form = nil
			m.lines = []string{errorLine(err.Error())}
			m.output.SetContentLines(m.lines)
			m.scr = screenOutput
			return m, nil
		}
		m.conn = conn
		m.connOK = true

		switch {
		case m.connAnswers.Remember && m.storePath != "":
			if err := conn.Save(m.storePath); err != nil {
				m.connNote = fmt.Sprintf("could not save the connection: %v", err)
			} else {
				m.connNote = fmt.Sprintf("saved 0600 to %s", m.storePath)
			}
		case m.connAnswers.Remember:
			m.connNote = "no credential file location available; this session only"
		default:
			m.connNote = ""
		}
		return m, m.startMenu()

	case screenMenu:
		verb := *m.chosen
		m.pendingVerb = verb
		m.form = nil
		if verb == "" {
			m.quitting = true
			return m, tea.Quit
		}
		// The source suggestions are fetched before the form opens so the field
		// can offer real ids instead of asking the user to remember them.
		if verb == "query" || verb == "export" {
			return m, m.loadSources(verb)
		}
		return m, m.startCommand(verb, nil)

	case screenCommand:
		cmd, err := buildCommand(m.verb, m.answers, m.conn)
		if err != nil {
			m.form = nil
			m.lines = []string{errorLine(err.Error())}
			m.output.SetContentLines(m.lines)
			m.scr = screenOutput
			return m, nil
		}
		m.form = nil
		return m, m.runCommand(cmd)
	}

	m.form = nil
	return m, nil
}

// loadSources asks the CLI for the current source ids. A failure is not fatal:
// the field simply degrades to free text.
func (m *Model) loadSources(verb string) tea.Cmd {
	runner := m.runner
	runner.Timeout = ogr.SourcesTimeout
	runner.Env = append(append([]string{}, runner.Env...), m.conn.Env()...)
	args := append(ogr.NewSourcesCmd(m.conn.Config).Args(), "--ids")

	ctx, cancel := context.WithCancel(context.Background())
	exited := make(chan struct{})
	m.cancel, m.exited = cancel, exited
	m.scr = screenLoading
	return tea.Batch(m.spinner.Tick, func() tea.Msg {
		defer close(exited)
		out, err := runner.Capture(ctx, args...)
		if err != nil {
			return sourcesMsg{err: err}
		}
		return sourcesMsg{ids: ogr.ParseSources(out)}
	})
}

// runCommand streams a subprocess into the output pane.
func (m *Model) runCommand(cmd ogr.Command) tea.Cmd {
	args := cmd.Args()
	m.invocation = m.runner.Describe(args)
	m.lines = []string{invocationLine(m.invocation)}
	m.output.SetContentLines(m.lines)
	m.output.GotoBottom()
	m.runErr = nil
	m.stopped, m.sawError = false, false
	m.started = time.Now()
	m.scr = screenRunning

	// Credentials travel in the child's environment, never in its argv, so the
	// displayed invocation above is safe to show verbatim.
	runner := m.runner
	runner.Env = append(append([]string{}, runner.Env...), m.conn.Env()...)
	// The CLI writes to a pipe, so it cannot measure the pane itself.
	runner.Env = append(runner.Env, fmt.Sprintf("COLUMNS=%d", m.output.Width()))

	ctx, cancel := context.WithCancel(context.Background())
	exited := make(chan struct{})
	m.cancel, m.exited = cancel, exited

	lines := make(chan ogr.Line, 128)
	done := make(chan error, 1)
	m.stream, m.done = lines, done

	go func() {
		err := runner.Stream(ctx, args, func(l ogr.Line) {
			select {
			case lines <- l:
			case <-ctx.Done():
			}
		})
		close(lines)
		done <- err
		close(exited)
	}()

	return tea.Batch(m.spinner.Tick, waitForStream(lines, done))
}

// waitForStream delivers the next line, and the result only after the last one. Waiting for
// both at once let the result overtake buffered lines, which dropped the end of the output.
func waitForStream(lines <-chan ogr.Line, done <-chan error) tea.Cmd {
	return func() tea.Msg {
		if l, ok := <-lines; ok {
			return streamLineMsg(l)
		}
		return streamDoneMsg{err: <-done}
	}
}

// updateRunning collects streamed output and ends the run.
func (m Model) updateRunning(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case streamLineMsg:
		m.appendLine(string(msg.Text), ogr.Line(msg).IsStderr())
		return m, waitForStream(m.stream, m.done)

	case tea.KeyPressMsg:
		if msg.String() == "esc" && m.cancel != nil {
			m.stopped = true
			m.cancel()
			return m, nil
		}
		var cmd tea.Cmd
		m.output, cmd = m.output.Update(msg)
		return m, cmd

	case streamDoneMsg:
		m.runErr = msg.err
		m.scr = screenOutput
		return m, nil

	case spinner.TickMsg:
		var cmd tea.Cmd
		m.spinner, cmd = m.spinner.Update(msg)
		return m, cmd
	}
	return m, nil
}

// appendLine adds one line of subprocess output and keeps the view pinned to
// the bottom, which is where progress appears, unless the user scrolled up.
func (m *Model) appendLine(text string, stderr bool) {
	if stderr {
		// The CLI also writes warnings and hints there. An error ends the run, so what
		// follows one belongs to it.
		m.sawError = m.sawError || strings.Contains(strings.ToLower(text), "error")
		style := warningStyle
		if m.sawError {
			style = errorStyle
		}
		text = style.Render(text)
	}
	follow := m.output.AtBottom()
	m.lines = append(m.lines, text)
	m.output.SetContentLines(m.lines)
	if follow {
		m.output.GotoBottom()
	}
}

// updateOutput handles the finished-run pane.
func (m Model) updateOutput(msg tea.Msg) (tea.Model, tea.Cmd) {
	key, ok := msg.(tea.KeyPressMsg)
	if !ok {
		return m, nil
	}
	switch key.String() {
	case "q", "esc":
		return m, m.startMenu()
	case "r":
		if m.verb != "" && m.answers != nil {
			if cmd, err := buildCommand(m.verb, m.answers, m.conn); err == nil {
				if d, ok := cmd.(interface{ Destructive() bool }); ok && d.Destructive() {
					// Dropping data takes a fresh yes in the form, never one stray key.
					return m, m.startCommand(m.verb, nil)
				}
				return m, m.runCommand(cmd)
			}
		}
		return m, m.startMenu()
	}
	var cmd tea.Cmd
	m.output, cmd = m.output.Update(msg)
	return m, cmd
}

// View renders the active screen.
func (m Model) View() tea.View {
	v := tea.NewView(m.render())
	v.AltScreen = true
	return v
}

func (m Model) render() string {
	if m.form != nil {
		return m.formView()
	}
	switch m.scr {
	case screenRunning:
		return m.runningView()
	case screenOutput:
		return m.outputView()
	case screenLoading:
		return m.loadingView()
	}
	return ""
}

// formView renders the active form with a header line.
func (m Model) formView() string {
	title := map[screen]string{
		screenMenu:    "Oracle Graph RAG",
		screenWizard:  "Connection",
		screenCommand: m.verb,
	}[m.scr]
	for _, v := range verbs() {
		if m.scr == screenCommand && v.Verb == m.verb {
			title = v.Desc // the form below is titled with the command itself
		}
	}

	var b strings.Builder
	conn := ""
	if m.connOK {
		conn = m.conn.String()
	}
	b.WriteString(m.header(title, conn))
	if m.connNote != "" {
		b.WriteString("\n  ")
		b.WriteString(mutedStyle.Render(ansi.Truncate(m.connNote, maxInt(20, m.width-3), "…")))
	}
	b.WriteString("\n\n  ")
	b.WriteString(strings.ReplaceAll(m.form.View(), "\n", "\n  "))
	switch {
	case m.scr == screenMenu:
		b.WriteString("\n  " + mutedStyle.Render("ctrl+e connection • esc quit"))
	case m.scr == screenWizard && !m.connOK:
		b.WriteString("\n  " + mutedStyle.Render("shift+tab back • esc quit"))
	default:
		b.WriteString("\n  " + mutedStyle.Render("shift+tab back • esc menu"))
	}
	return b.String()
}

// header is the first line of every screen: where you are, then one detail cut to fit.
func (m Model) header(title, detail string) string {
	left := titleStyle.Render("  " + title + "  ")
	detail = strings.Join(strings.Fields(detail), " ")
	return left + mutedStyle.Render(ansi.Truncate(detail, maxInt(0, m.width-lipgloss.Width(left)-1), "…"))
}

// shortInvocation drops the folder the CLI lives in; the full command heads the output.
func (m Model) shortInvocation() string {
	return strings.Replace(m.invocation, m.runner.Bin, filepath.Base(m.runner.Bin), 1)
}

// loadingView covers the wait for the source ids, which takes a database connection.
func (m Model) loadingView() string {
	return m.header(m.pendingVerb, m.conn.String()) + "\n\n  " + m.spinner.View() +
		mutedStyle.Render("looking up the indexed folders") +
		"\n\n  " + mutedStyle.Render("esc skip • ctrl+c quit")
}

// runningView shows the spinner above the live output pane.
func (m Model) runningView() string {
	state := time.Since(m.started).Round(time.Second).String()
	if m.stopped {
		state = "stopping"
	}
	status := "  " + m.spinner.View() + mutedStyle.Render(state+" • esc stop • ctrl+c quit")
	return strings.Join([]string{
		m.header("running", m.shortInvocation()), "", panelStyle.Render(m.output.View()), "", status,
	}, "\n")
}

// outputView renders the finished (or failed) run.
func (m Model) outputView() string {
	title, footer := "finished", "  "+successStyle.Render("done")
	var exit *ogr.ExitError
	switch {
	case m.stopped:
		title, footer = "stopped", "  "+warningStyle.Render("stopped")
	case errors.As(m.runErr, &exit):
		// The pane above already holds the CLI's own message.
		title, footer = "failed", "  "+errorStyle.Render(fmt.Sprintf("failed (exit %d)", exit.Code))
	case m.runErr != nil:
		title, footer = "failed", "  "+errorStyle.Render(fmt.Sprintf("failed: %v", m.runErr))
	}
	keys := "q menu • r rerun • ctrl+c quit"
	if m.output.TotalLineCount() > m.output.Height() {
		keys = "↑/↓ scroll • " + keys
	}
	hint := mutedStyle.Render("  " + keys)
	if lipgloss.Width(footer)+lipgloss.Width(hint) > m.width {
		hint = "\n" + mutedStyle.Render("  "+ansi.Truncate(keys, maxInt(10, m.width-3), "…"))
	}
	if m.invocation == "" {
		// A build/validation error never reached a subprocess.
		return errorStyle.Render("  could not run") + "\n\n  " +
			strings.ReplaceAll(strings.Join(m.lines, "\n  "), "\n  \n", "\n\n  ") +
			"\n\n" + hint
	}
	return strings.Join([]string{
		m.header(title, m.shortInvocation()),
		"",
		panelStyle.Render(m.output.View()),
		"",
		footer + hint,
	}, "\n")
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
