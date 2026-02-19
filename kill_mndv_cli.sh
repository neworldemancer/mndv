#!/usr/bin/env bash

# Find all python processes running mndv_cli.py
pids=$(pgrep -f "python.*mndv_cli.py")

if [ -z "$pids" ]; then
    echo "No mndv_cli.py processes found."
    exit 0
fi

echo "Killing mndv_cli.py processes:"
echo "$pids"

# First try graceful terminate
kill $pids

# Wait a bit
sleep 2

# Check if any survived
still_running=$(pgrep -f "python.*mndv_cli.py")

if [ -n "$still_running" ]; then
    echo "Force killing remaining:"
    echo "$still_running"
    kill -9 $still_running
fi

echo "Done."