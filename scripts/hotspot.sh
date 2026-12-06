#!/usr/bin/env bash
set -euo pipefail

# NetworkManager ile internetsiz yerel Wi-Fi hotspot + mDNS (neo-pi.local)
SSID="${NEO_HOTSPOT_SSID:-NeoAutonomy}"
PASS="${NEO_HOTSPOT_PASS:-neoflight123}"
IFACE="${NEO_WIFI_IFACE:-wlan0}"
CON_NAME="neo-hotspot"

echo "mDNS hostname ayarlanıyor: neo-pi.local"
sudo hostnamectl set-hostname neo-pi
sudo systemctl enable --now avahi-daemon

nmcli connection delete "${CON_NAME}" >/dev/null 2>&1 || true
nmcli device wifi hotspot ifname "${IFACE}" con-name "${CON_NAME}" ssid "${SSID}" password "${PASS}"
nmcli connection modify "${CON_NAME}" connection.autoconnect yes
echo "Hotspot aktif: SSID=${SSID} | Arayüz: http://neo-pi.local:8000"
