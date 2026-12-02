#!/bin/zsh
set -euo pipefail
CS230_QUERY_GUI=${0:A:h}
CS230_QUERY_PYTHON=${QUERY_GUI_PYTHON:-python3}
print 'Open http://127.0.0.1:8781/ after startup. Keep this terminal open.'
exec "$CS230_QUERY_PYTHON" "$CS230_QUERY_GUI/launch.py" "$@"
