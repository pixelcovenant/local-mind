#!/usr/bin/env bash
# One command to build, test and run Local Mind.
#   tools/build.sh release   optimized build in build/release
#   tools/build.sh debug     debug build with sanitizers in build/debug
#   tools/build.sh test      sanitizer build, then every test
#   tools/build.sh run       release build, then runs localmind --version
#   tools/build.sh bench     release build, then the SSD benchmark
#   tools/build.sh train     release build, then starts PMM training in the background
#   tools/build.sh stop      stops PMM training cleanly (it saves a checkpoint)
#   tools/build.sh chat      chat with the newest PMM checkpoint
set -euo pipefail

run_folder="data/runs/pmm1"

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

configure_and_build() {
  local build_type="$1"
  local build_dir="$2"
  local sanitize="$3"
  cmake -S . -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE="$build_type" -DLOCALMIND_SANITIZE="$sanitize" > /dev/null
  cmake --build "$build_dir"
}

prepare_bench_folder() {
  # Page files must not be copy-on-write on btrfs: every page write would
  # otherwise fragment the file and write extra data. New files inherit the
  # folder's no-copy-on-write flag.
  mkdir -p data/bench
  if [[ "$(stat -f -c %T data)" == "btrfs" ]]; then
    chattr +C data/bench
  fi
}

command="${1:-}"
case "$command" in
  release)
    configure_and_build Release build/release OFF
    ;;
  debug)
    configure_and_build Debug build/debug ON
    ;;
  test)
    configure_and_build Debug build/debug ON
    ctest --test-dir build/debug --output-on-failure
    ;;
  run)
    configure_and_build Release build/release OFF
    build/release/localmind --version
    ;;
  bench)
    configure_and_build Release build/release OFF
    prepare_bench_folder
    shift
    build/release/ssd_bench "$@"
    ;;
  train)
    configure_and_build Release build/release OFF
    if systemctl --user is-active --quiet localmind-training; then
      echo "Training is already running. tools/build.sh stop stops it." >&2
      exit 1
    fi
    mkdir -p "$run_folder"
    # A separate user service (its own control group): training keeps running
    # after this terminal or the program that started it closes, and if the
    # system's out-of-memory guard stops some other program, training is not
    # taken down with it.
    # KillMode=mixed: a stop goes to the supervisor alone, which stops the
    # trainer itself; saving a checkpoint can take minutes, hence the timeout.
    # Owner's budget (2026-12-13): at most 8 GB of system RAM. Training starts at
    # the lowest CPU and disk priority; the supervisor raises it above background
    # programs unless the owner is at the PC and needs the processor
    # (tools/priority_mode.py). The 3 GB graphics memory cap is set by the
    # supervisor (graphics_memory_limit_mib).
    systemd-run --user --unit=localmind-training --collect --quiet \
      -p KillMode=mixed -p TimeoutStopSec=300 \
      -p MemoryMax=8G -p MemorySwapMax=0 -p Nice=19 -p CPUWeight=1 -p IOWeight=1 \
      --working-directory="$PWD" \
      -p StandardOutput="append:$PWD/$run_folder/supervisor_output.log" \
      -p StandardError="append:$PWD/$run_folder/supervisor_output.log" \
      python3 -I tools/train_supervisor.py data/prepared "$run_folder"
    echo "Training started. Progress: $run_folder/log.csv, samples: $run_folder/samples.txt"
    ;;
  stop)
    # Stopping the service sends the supervisor the same request to stop
    # (SIGTERM); it saves a checkpoint first.
    if systemctl --user is-active --quiet localmind-training; then
      systemctl --user stop localmind-training
    else
      echo "Training was not running."
    fi
    ;;
  teach)
    # The teachers take turns writing chats until stopped; it survives the
    # Claude app closing. Each batch stops its own teacher when asked to stop.
    if systemctl --user is-active --quiet localmind-teaching; then
      echo "The teaching loop is already running."
      exit 0
    fi
    systemd-run --user --unit=localmind-teaching --collect --quiet \
      -p KillMode=mixed -p TimeoutStopSec=120 \
      --working-directory="$PWD" \
      -p StandardOutput="append:$PWD/data/teacher_chats/teach_loop.log" \
      -p StandardError="append:$PWD/data/teacher_chats/teach_loop.log" \
      python3 -I tools/teach_loop.py
    echo "Teaching loop started. Log: data/teacher_chats/teach_loop.log"
    ;;
  stop-teaching)
    if systemctl --user is-active --quiet localmind-teaching; then
      systemctl --user stop localmind-teaching
    else
      echo "The teaching loop was not running."
    fi
    ;;
  watch)
    # The progress window. It only reads files, so it can be opened and
    # closed at any time without touching training.
    cmake --build build/release --target localmind_monitor
    setsid build/release/localmind_monitor "$run_folder" > /dev/null 2>&1 &
    echo "Progress window opened."
    ;;
  chat)
    configure_and_build Release build/release OFF
    # Chat runs on the CPU (mind/chat_main.cpp), so games keep the graphics
    # card. It runs at normal priority: the owner is using it when it runs.
    systemd-run --user --scope --quiet -p MemoryMax=8G -p MemorySwapMax=0 \
      python3 -I tools/chat.py "$run_folder"
    ;;
  *)
    echo "Usage: tools/build.sh release|debug|test|run|bench|train|stop|teach|stop-teaching|watch|chat [bench options]" >&2
    exit 1
    ;;
esac
