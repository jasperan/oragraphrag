package ogr

import (
	"os"
	"path/filepath"
	"strings"
)

// FromInstall reads the connection install.sh wrote to the .env of a clone, looking in
// dir and its parent (the TUI is usually started from gotui/). It returns the file used.
func FromInstall(dir string) (Connection, string, bool) {
	abs, err := filepath.Abs(dir)
	if err != nil {
		return Connection{}, "", false
	}
	for _, d := range []string{abs, filepath.Dir(abs)} {
		file := filepath.Join(d, ".env")
		raw, err := os.ReadFile(file)
		if err != nil {
			continue
		}
		var c Connection
		for _, line := range strings.Split(string(raw), "\n") {
			key, value, ok := strings.Cut(strings.TrimSpace(line), "=")
			if !ok {
				continue
			}
			value = strings.Trim(value, `"'`)
			switch key {
			case "OGR__ORACLE__USERNAME":
				c.Username = value
			case "OGR__ORACLE__PASSWORD":
				c.Password = value
			case "OGR__ORACLE__DSN":
				c.DSN = value
			}
		}
		if c.Validate() != nil {
			continue
		}
		if cfg := filepath.Join(d, "config.yaml"); fileExists(cfg) {
			c.Config = cfg
		}
		return c, file, true
	}
	return Connection{}, "", false
}

func fileExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && !info.IsDir()
}
