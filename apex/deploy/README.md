# APEX systemd install (run once on the Linux laptop):
#   sudo useradd -r -m -d /opt/global-market-scanners apex  # or use your user
#   sudo cp apex/deploy/apex-*.service apex/deploy/apex-backup.timer /etc/systemd/system/
#   sudo systemctl daemon-reload
#   sudo systemctl enable --now apex-scheduler apex-api apex-backup.timer
#   # template worker (optional, for isolated heavy workers):
#   sudo systemctl enable --now apex-worker@market_data_us
#
# Adjust User= and WorkingDirectory= in the units to match the install path.
