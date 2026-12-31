package ui

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"

	"github.com/jasperan/oragraphrag/gotui/internal/ogr"
)

var testConn = ogr.Connection{DSN: "h:1/s", Username: "u", Password: "p"}

// runShell runs a shell script through the TUI until it finishes.
func runShell(t *testing.T, script string) Model {
	t.Helper()
	m := New(ogr.Runner{Bin: "/bin/sh", Prefix: []string{"-c", script}}, testConn, true, "", false, "")
	m.form = nil
	m.runCommand(ogr.NewSourcesCmd(""))
	var next tea.Model = m
	for next.(Model).scr == screenRunning {
		next, _ = next.Update(waitForStream(m.stream, m.done)())
	}
	return next.(Model)
}

// The result must not overtake the output: the end of it used to be dropped.
func TestTheLastLinesOfOutputAreKept(t *testing.T) {
	m := runShell(t, "seq 1 100")
	if len(m.lines) != 101 || m.lines[100] != "100" {
		t.Fatalf("got %d lines ending in %q, want the command and 1 to 100", len(m.lines), m.lines[len(m.lines)-1])
	}
}

func TestFinishedOutputScrolls(t *testing.T) {
	m := runShell(t, "seq 1 100")
	if !strings.Contains(m.render(), "scroll") {
		t.Error("nothing says that the output scrolls")
	}
	updated, _ := m.Update(press(tea.KeyPgUp))
	if got := updated.(Model); got.output.YOffset() >= m.output.YOffset() {
		t.Fatalf("page up left the offset at %d", got.output.YOffset())
	}
}

// Output is laid out for the pane, and what is still too long wraps instead of being cut.
func TestOutputFitsANarrowPane(t *testing.T) {
	m := runShell(t, "echo columns=$COLUMNS; echo "+strings.Repeat("word ", 30)+"end")
	if m.lines[1] != "columns=76" {
		t.Errorf("the CLI was told %q, want the pane width", m.lines[1])
	}
	updated, _ := m.Update(tea.WindowSizeMsg{Width: 42, Height: 40})
	view := updated.(Model).render()
	if !strings.Contains(view, "end") {
		t.Errorf("the long line was cut:\n%s", view)
	}
	for _, line := range strings.Split(view, "\n") {
		if w := lipgloss.Width(line); w > 42 {
			t.Errorf("%d columns wide in a 42 column terminal: %q", w, line)
		}
	}
}

func TestAFailedRunShowsItsExitStatusOnce(t *testing.T) {
	m := runShell(t, "printf 'error: no %s\\n' listener >&2; exit 3")
	view := m.render()
	if !strings.Contains(view, "failed (exit 3)") || strings.Count(view, "no listener") != 1 {
		t.Fatalf("want the status and one copy of the message:\n%s", view)
	}
}

// Leaving must end the subprocess, or an ingest goes on with nobody watching.
func TestStoppingEndsTheSubprocess(t *testing.T) {
	for name, key := range map[string]tea.KeyPressMsg{"esc": press(tea.KeyEscape), "ctrl+c": ctrl('c')} {
		t.Run(name, func(t *testing.T) {
			m := New(ogr.Runner{Bin: "/bin/sh", Prefix: []string{"-c", "sleep 60"}}, testConn, true, "", false, "")
			m.form = nil
			m.runCommand(ogr.NewSourcesCmd(""))
			updated, cmd := m.Update(key)
			if cmd != nil {
				cmd()
			}
			msg := waitForStream(m.stream, m.done)()
			if done, ok := msg.(streamDoneMsg); !ok || done.err == nil {
				t.Fatalf("the subprocess was not stopped: %#v", msg)
			}
			if name == "esc" {
				final, _ := updated.Update(msg)
				if view := final.(Model).render(); !strings.Contains(view, "stopped") {
					t.Fatalf("the view does not say it was stopped:\n%s", view)
				}
			}
		})
	}
}

// r after a rebuild must ask again, not drop the schema a second time.
func TestRerunAsksAgainBeforeDeletingData(t *testing.T) {
	m := New(ogr.Runner{Bin: "/bin/false"}, testConn, true, "", false, "")
	m.form, m.scr, m.verb = nil, screenOutput, "init-db"
	m.answers = &commandAnswers{Rebuild: true}
	updated, _ := m.Update(press('r'))
	got := updated.(Model)
	if got.scr != screenCommand || got.answers.Rebuild {
		t.Fatalf("screen %v, rebuild %v: want the form with its default answer", got.scr, got.answers.Rebuild)
	}
}

func TestTheConnectionCanBeChangedFromTheMenu(t *testing.T) {
	m := New(ogr.Runner{}, testConn, true, "", false, "")
	updated, _ := m.Update(ctrl('e'))
	if got := updated.(Model); got.scr != screenWizard || got.connAnswers.Host != "h" {
		t.Fatalf("screen %v, want the wizard with the current connection", got.scr)
	}
	updated, _ = updated.Update(press(tea.KeyEscape))
	if got := updated.(Model); got.scr != screenMenu || got.quitting {
		t.Fatalf("esc went to screen %v, want the menu", got.scr)
	}
}

// Looking up the folders needs a connection, so it can be slow and needs the credentials.
func TestTheSourceLookupShowsProgressAndCanBeSkipped(t *testing.T) {
	m := New(ogr.Runner{Bin: "/bin/sh", Prefix: []string{"-c", "echo $OGR__ORACLE__USERNAME"}}, testConn, true, "", false, "")
	m.form, m.pendingVerb = nil, "query"
	cmd := m.loadSources("query")
	if view := m.render(); !strings.Contains(view, "looking up") {
		t.Fatalf("the lookup shows %q", view)
	}
	var ids []string
	for _, c := range cmd().(tea.BatchMsg) {
		if msg, ok := c().(sourcesMsg); ok {
			ids = msg.ids
		}
	}
	if len(ids) != 1 || ids[0] != "u" {
		t.Errorf("ids = %q, want the lookup to run with the connection", ids)
	}
	updated, _ := m.Update(press(tea.KeyEscape))
	form := updated.(Model).form
	if updated.(Model).scr != screenCommand {
		t.Fatal("esc did not open the form")
	}
	if late, _ := updated.Update(sourcesMsg{ids: []string{"late"}}); late.(Model).form != form {
		t.Error("a late answer replaced the open form")
	}
}

func TestEveryMenuRowShowsInANarrowTerminal(t *testing.T) {
	var m tea.Model = New(ogr.Runner{}, testConn, true, "", false, "")
	m, _ = m.Update(tea.WindowSizeMsg{Width: 42, Height: 24})
	view := m.(Model).render()
	for _, v := range append(verbs(), struct{ Verb, Desc string }{"quit", "Exit"}) {
		if !strings.Contains(view, v.Verb) || !strings.Contains(view, v.Desc) {
			t.Errorf("%q is not on screen:\n%s", v.Verb, view)
		}
	}
}

func TestExitErrorSurvivesWrapping(t *testing.T) {
	m := runShell(t, "exit 2")
	var exit *ogr.ExitError
	if !errors.As(fmt.Errorf("run: %w", m.runErr), &exit) || exit.ExitCode() != 2 {
		t.Fatalf("runErr = %v, want exit code 2", m.runErr)
	}
}
