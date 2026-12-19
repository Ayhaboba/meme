'use strict';
const extension = globalThis.browser || globalThis.chrome;
const tag = document.createElement('div');
tag.style.cssText = 'all:initial;position:fixed;left:16px;bottom:18px;z-index:2147483647;pointer-events:none';
const shadow = tag.attachShadow({mode:'closed'});
const badge = document.createElement('div');
badge.style.cssText = 'font:13px system-ui;color:#e3f7f1;background:#0b201d;border:1px solid #41655d;box-shadow:0 6px 26px #0007;border-radius:8px;padding:8px 11px;max-width:calc(100vw - 54px)';
shadow.append(badge);
let busy = false;
async function refresh() {
  const pair = pairOf(location.href);
  if (!pair || document.hidden) {tag.remove();return;}
  if (busy) return;
  if (!tag.isConnected) { badge.textContent = 'Meme · проверка данных'; document.body.append(tag); }
  busy = true;
  try {
    const r = await extension.runtime.sendMessage({op:'overlay',pair});
    if (pair !== pairOf(location.href) || document.hidden) {tag.remove();return;}
    badge.textContent = 'Meme · ' + (r?.text || 'журнал недоступен');
  } catch {badge.textContent = 'Meme · расширение недоступно';}
  finally {busy = false;}
}
let path=location.href;
function watchRoute() {
  if (location.href !== path) {path=location.href;tag.remove();void refresh();}
}
setInterval(watchRoute,300);
setInterval(refresh,1400);
document.addEventListener('visibilitychange',refresh);
void refresh();
