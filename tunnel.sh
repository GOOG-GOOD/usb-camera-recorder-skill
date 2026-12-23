#!/bin/bash
# 外网访问穿透助手 —— 三种方案按优先级自动尝试
# 用法: ./tunnel.sh            # 自动选择可用方案
#       ./tunnel.sh cloudflare # 指定方案
cd "$(dirname "$0")"

ensure_web() {
  # 确保 Web 服务已启动（仅网页模式）
  curl -s -o /dev/null --max-time 2 http://127.0.0.1:8899/ || ./start_web.sh &
  sleep 1
}

case "${1:-auto}" in
  cloudflare|auto)
    if command -v cloudflared >/dev/null 2>&1; then
      ensure_web
      echo "▶ Cloudflare 快速隧道启动中，下方 URL 即外网地址（手机可直接访问）："
      cloudflared tunnel --url http://127.0.0.1:8899
      exit 0
    fi
    [ "$1" = "cloudflare" ] && { echo "未安装 cloudflared。安装: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/"; exit 1; }
    ;&
  frp)
    if command -v frpc >/dev/null 2>&1 && [ -f frpc.toml ]; then
      ensure_web
      echo "▶ frp 穿透启动（配置见 frpc.toml）："
      frpc -c frpc.toml
      exit 0
    fi
    [ "$1" = "frp" ] && { echo "未安装 frpc 或缺少 frpc.toml。参考 https://github.com/fatedier/frp"; exit 1; }
    ;&
  tailscale)
    if command -v tailscale >/dev/null 2>&1; then
      ensure_web
      echo "▶ Tailscale 已就绪。外网地址："
      tailscale ip -4 | head -1
      echo "   （手机也装 Tailscale 并登录同一账号即可访问上面地址:8899）"
      exit 0
    fi
    echo "三种穿透工具均未安装。推荐任选其一："
    echo "  1) Tailscale（最简单，免费）: curl -fsSL https://tailscale.com/install.sh | sh"
    echo "  2) Cloudflare Tunnel（免费临时域名）: 参考 cloudflare.com 文档安装 cloudflared"
    echo "  3) frp（需自有服务器）: https://github.com/fatedier/frp"
    echo "安装后重新运行 ./tunnel.sh 即可自动接管。"
    exit 1
    ;;
esac
