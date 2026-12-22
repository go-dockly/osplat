package main

import (
	"encoding/json"
	"fmt"
	"os"
	"sync"
	"time"
)

// The lines a GUI reads how far a run is from; the format is described in
// progress/progress.odin, which has the same for osplat itself.
const (
	progressEnv    = "OSPLAT_PROGRESS"
	progressPrefix = "@@osplat "
	progressEvery  = 250 * time.Millisecond
)

type progressEvent struct {
	Stage string `json:"stage"`
	Done  int    `json:"done,omitempty"`
	Total int    `json:"total,omitempty"`
}

var progressState struct {
	sync.Mutex
	stage string
	at    time.Time
}

// progressLine is the line for done of total (0: not known).
func progressLine(stage string, done, total int) string {
	data, _ := json.Marshal(progressEvent{stage, done, total})
	return progressPrefix + string(data) + "\n"
}

// progress prints it if asked for: at most every progressEvery, a stage's
// first and last always.
func progress(stage string, done, total int) {
	if os.Getenv(progressEnv) != "1" {
		return
	}
	s := &progressState
	s.Lock()
	defer s.Unlock()
	if stage == s.stage && done < total && time.Since(s.at) < progressEvery {
		return
	}
	s.stage, s.at = stage, time.Now()
	fmt.Print(progressLine(stage, done, total))
}
