#!/bin/bash
PID_FILE=/tmp/run_v1.pid
LOG=/home/ubuntu/mulEMO/ch-sims-v2/logs/watchdog.log
ALERT_LOG=/home/ubuntu/mulEMO/ch-sims-v2/logs/alert.log
TARGET_PID=$(cat $PID_FILE 2>/dev/null)
PRV_STATE="unknown"

while true; do
  CUR_STATE="unknown"
  if [ -z "$TARGET_PID" ]; then
    CUR_STATE="no_pid"
  elif kill -0 $TARGET_PID 2>/dev/null; then
    CUR_STATE="alive"
    ETIME=$(ps -p $TARGET_PID -o etime= 2>/dev/null | tr -d ' ')
    GPU=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null)
    echo "$(date '+%Y-%m-%d %H:%M:%S') PID=$TARGET_PID alive etime=$ETIME gpu=${GPU}%" >> $LOG
  else
    CUR_STATE="dead"
    echo "$(date '+%Y-%m-%d %H:%M:%S') ALERT PID=$TARGET_PID is dead!" >> $ALERT_LOG
    echo "$(date '+%Y-%m-%d %H:%M:%S') ALERT PID=$TARGET_PID is dead!" >> $LOG
    # 也 dump tail 日志方便分析
    echo "--- last 30 lines of run_v1.log ---" >> $ALERT_LOG
    tail -30 /home/ubuntu/mulEMO/ch-sims-v2/logs/run_v1.log >> $ALERT_LOG 2>&1
    exit 0
  fi
  PRV_STATE=$CUR_STATE
  sleep 60
done
