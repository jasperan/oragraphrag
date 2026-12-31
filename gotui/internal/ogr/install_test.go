package ogr

import (
	"os"
	"path/filepath"
	"testing"
)

func TestFromInstallReadsTheParentEnvFile(t *testing.T) {
	clone := t.TempDir()
	tui := filepath.Join(clone, "gotui")
	if err := os.Mkdir(tui, 0o755); err != nil {
		t.Fatal(err)
	}
	env := "ORACLE_PORT=1621\nOGR__ORACLE__USERNAME=ORAGRAPH\nOGR__ORACLE__PASSWORD=pw=1\nOGR__ORACLE__DSN=localhost:1621/FREEPDB1\n"
	if err := os.WriteFile(filepath.Join(clone, ".env"), []byte(env), 0o600); err != nil {
		t.Fatal(err)
	}
	c, _, ok := FromInstall(tui)
	if !ok || c.Username != "ORAGRAPH" || c.Password != "pw=1" || c.DSN != "localhost:1621/FREEPDB1" {
		t.Fatalf("FromInstall() = %+v, %v", c, ok)
	}
}

func TestFromInstallNeedsACompleteConnection(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, ".env"), []byte("OGR__ORACLE__USERNAME=X\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, _, ok := FromInstall(dir); ok {
		t.Fatal("an incomplete .env must not be used")
	}
}
