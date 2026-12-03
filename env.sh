# 사용법: source env.sh  (프로젝트 전용 환경, ~/.zshrc는 건드리지 않음)
export JAVA_HOME=/opt/homebrew/opt/openjdk@17
export PATH="$JAVA_HOME/bin:$PATH"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-${(%):-%x}}")" && pwd)"
export PROJECT_ROOT
export SPARK_LOCAL_DIRS="$PROJECT_ROOT/data/tmp"
export PYSPARK_PYTHON="$PROJECT_ROOT/.venv/bin/python"
source "$PROJECT_ROOT/.venv/bin/activate"
