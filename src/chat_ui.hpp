#pragma once
// chat_ui.hpp — BLACKADDER v2.2 Tactical Dark Web Chat UI (Embedded · Zero-Dep · XSS-Safe · Safari-Proof)
// Based on 1picassoai/orochi (AGPL-3.0). 100% single-binary C++17 + Vulkan 1.2 (0% Python · 0% Node · 0% CDN).
namespace orochi {

static const char* OROCHI_CHAT_UI_HTML = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,viewport-fit=cover">
<meta name="color-scheme" content="dark">
<meta name="theme-color" content="#070a0e">
<title>BLACKADDER v2.2 — Vulkan 1.2 Tactical Desk</title>
<style>
:root{
  --bg:#070a0e;
  --panel:#0c1118;
  --panel2:#101720;
  --surface:#131c27;
  --surface2:#182433;
  --line:#1c2938;
  --line2:#26374b;
  --fg:#e6edf5;
  --muted:#879bb2;
  --dim:#5f738a;
  --acc:#4ef2b0;
  --acc-bg:rgba(78,242,176,.11);
  --acc-bd:rgba(78,242,176,.42);
  --amber:#f0b357;
  --amber-bg:rgba(240,179,87,.11);
  --amber-bd:rgba(240,179,87,.42);
  --blue:#67b4ff;
  --blue-bg:rgba(103,178,255,.11);
  --blue-bd:rgba(103,178,255,.38);
  --red:#ef5a5a;
  --red-bg:rgba(239,90,90,.12);
  --red-bd:rgba(239,90,90,.42);
  --sans:ui-sans-serif,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  --mono:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,"Liberation Mono",monospace;
  --sidebar-w:282px;
  --drawer-w:352px;
}
*{box-sizing:border-box}
html,body{margin:0;padding:0;width:100%;height:100dvh;overflow:hidden;background:var(--bg);color:var(--fg);font-family:var(--sans);-webkit-font-smoothing:antialiased}
button,input,select,textarea{font-family:inherit;color:inherit}
button{cursor:pointer}
::-webkit-scrollbar{width:7px;height:7px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:#233244;border-radius:99px}
::-webkit-scrollbar-thumb:hover{background:#31465e}

.app{display:flex;width:100%;height:100dvh;overflow:hidden;position:relative}

/* Scrims */
.scrim{display:none;position:fixed;inset:0;background:rgba(3,5,8,.68);backdrop-filter:blur(2px);z-index:40}
.scrim.show{display:block}
.app.dr-open .scrim{z-index:55}

/* Left Sidebar */
.sidebar{
  width:var(--sidebar-w);flex-shrink:0;background:var(--panel);
  border-right:1px solid var(--line);display:flex;flex-direction:column;
  height:100%;overflow:hidden;transition:margin-left .2s ease,transform .2s ease;z-index:50
}
.app.sb-collapsed .sidebar{margin-left:calc(var(--sidebar-w) * -1)}
.sb-head{
  padding:max(12px,env(safe-area-inset-top)) 12px 10px max(12px,env(safe-area-inset-left));
  border-bottom:1px solid var(--line);display:flex;align-items:center;justify-content:space-between;gap:8px;flex-shrink:0
}
.logo{display:flex;align-items:center;gap:8px;min-width:0}
.logo-mark{width:24px;height:24px;border-radius:6px;background:var(--acc-bg);border:1px solid var(--acc-bd);display:flex;align-items:center;justify-content:center;flex-shrink:0}
.logo-txt{display:flex;flex-direction:column;min-width:0}
.logo-title{font-family:var(--mono);font-size:12.5px;font-weight:800;letter-spacing:.7px;color:var(--acc);line-height:1.1}
.logo-sub{font-family:var(--mono);font-size:9.5px;color:var(--dim);letter-spacing:.4px}
.icon-btn{
  background:var(--surface);border:1px solid var(--line2);border-radius:7px;
  color:var(--muted);padding:5px 8px;font-family:var(--mono);font-size:11px;
  display:inline-flex;align-items:center;justify-content:center;gap:4px;white-space:nowrap
}
.icon-btn:hover{background:var(--surface2);color:var(--fg);border-color:#354c66}
.icon-btn.acc{background:var(--acc-bg);border-color:var(--acc-bd);color:var(--acc)}
.icon-btn.acc:hover{background:rgba(78,242,176,.18)}
.icon-btn:disabled{opacity:.45;cursor:not-allowed}

.sb-section{padding:10px 12px;border-bottom:1px solid var(--line);display:flex;flex-direction:column;gap:7px;flex-shrink:0}
.sec-row{display:flex;align-items:center;justify-content:space-between;gap:6px}
.sec-lbl{font-family:var(--mono);font-size:10px;font-weight:700;letter-spacing:.9px;text-transform:uppercase;color:var(--dim)}

/* Model Switcher List */
.model-list{display:flex;flex-direction:column;gap:5px;max-height:215px;overflow-y:auto;padding-right:2px}
.model-group{font-family:var(--mono);font-size:9.5px;color:var(--dim);padding:4px 2px 1px;text-transform:uppercase;letter-spacing:.5px}
.m-item{
  width:100%;text-align:left;background:var(--panel2);border:1px solid var(--line);
  border-radius:8px;padding:7px 9px;display:flex;flex-direction:column;gap:4px;transition:border-color .15s,background .15s
}
.m-item:hover:not(:disabled){border-color:var(--line2);background:var(--surface)}
.m-item.active{border-color:var(--acc-bd);background:rgba(78,242,176,.07)}
.m-item:disabled{opacity:.5;cursor:wait}
.m-top{display:flex;align-items:center;gap:6px;min-width:0}
.m-dot{width:7px;height:7px;border-radius:50%;background:#324459;flex-shrink:0}
.m-item.active .m-dot{background:var(--acc);box-shadow:0 0 8px rgba(78,242,176,.8)}
.m-name{font-family:var(--mono);font-size:11px;font-weight:600;color:var(--fg);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;flex:1}
.m-meta{display:flex;align-items:center;gap:5px;flex-wrap:wrap;font-family:var(--mono);font-size:9.5px;color:var(--muted)}
.badge{display:inline-flex;align-items:center;padding:1.5px 5px;border-radius:4px;font-family:var(--mono);font-size:9px;font-weight:700;letter-spacing:.3px;border:1px solid transparent;white-space:nowrap}
.badge.warm{background:var(--acc-bg);color:var(--acc);border-color:var(--acc-bd)}
.badge.cold{background:var(--amber-bg);color:var(--amber);border-color:var(--amber-bd)}
.badge.info{background:var(--blue-bg);color:var(--blue);border-color:var(--blue-bd)}
.badge.mut{background:var(--surface);color:var(--muted);border-color:var(--line2)}
.badge.red{background:var(--red-bg);color:var(--red);border-color:var(--red-bd)}

.switch-bar{display:none;align-items:center;gap:7px;padding:7px 9px;border-radius:8px;background:var(--amber-bg);border:1px solid var(--amber-bd);color:var(--amber);font-family:var(--mono);font-size:10.5px}
.switch-bar.show{display:flex}
.spin{width:11px;height:11px;border:2px solid rgba(240,179,87,.3);border-top-color:var(--amber);border-radius:50%;animation:rot .8s linear infinite;flex-shrink:0}
@keyframes rot{to{transform:rotate(360deg)}}

/* Chats List */
.sb-chats{flex:1;overflow-y:auto;padding:8px 10px;display:flex;flex-direction:column;gap:4px;min-height:0}
.chat-item{
  display:flex;align-items:center;gap:6px;padding:7px 9px;border-radius:8px;
  border:1px solid transparent;background:transparent;text-align:left;cursor:pointer;min-width:0
}
.chat-item:hover{background:var(--panel2);border-color:var(--line)}
.chat-item.active{background:var(--surface);border-color:var(--line2)}
.chat-meta{flex:1;min-width:0}
.chat-title{font-size:12px;font-weight:600;color:var(--fg);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.chat-sub{font-family:var(--mono);font-size:9.5px;color:var(--dim);margin-top:2px}
.chat-acts{display:flex;gap:2px;opacity:.0;transition:opacity .12s;flex-shrink:0}
.chat-item:hover .chat-acts,.chat-item.active .chat-acts{opacity:1}
.mini-act{background:transparent;border:0;color:var(--dim);padding:3px 5px;border-radius:4px;font-size:11px;line-height:1}
.mini-act:hover{color:var(--fg);background:var(--surface2)}
.mini-act.del:hover{color:var(--red);background:var(--red-bg)}

.sb-foot{
  padding:9px 12px max(9px,env(safe-area-inset-bottom)) max(12px,env(safe-area-inset-left));
  border-top:1px solid var(--line);display:flex;flex-direction:column;gap:6px;flex-shrink:0
}
.exp-row{display:flex;gap:6px}
.exp-row button{flex:1}
.credit{font-family:var(--mono);font-size:9px;color:var(--dim);line-height:1.35;text-align:center}

/* Main Column */
.main{flex:1;min-width:0;display:flex;flex-direction:column;height:100%;position:relative;overflow:hidden;background:radial-gradient(1200px 420px at 50% -180px,rgba(78,242,176,.05),transparent 65%),var(--bg)}

header{
  padding:max(9px,env(safe-area-inset-top)) 14px 9px;border-bottom:1px solid var(--line);
  background:rgba(12,17,24,.94);backdrop-filter:blur(8px);flex-shrink:0;z-index:10
}
.top-row{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px;min-width:0}
.top-left{display:flex;align-items:center;gap:8px;min-width:0;flex:1}
.top-right{display:flex;align-items:center;gap:6px;flex-shrink:0}
.model-chip{
  display:flex;align-items:center;gap:7px;min-width:0;background:var(--panel2);border:1px solid var(--line2);
  border-radius:8px;padding:4px 9px;max-width:100%
}
.model-chip .mc-name{font-family:var(--mono);font-size:11.5px;font-weight:700;color:var(--fg);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.model-chip .mc-q{font-family:var(--mono);font-size:10px;color:var(--acc);white-space:nowrap}
.dory-bar{display:none;align-items:center;gap:4px;background:var(--panel2);border:1px solid var(--line2);border-radius:8px;padding:3px 4px}
.dory-bar.show{display:inline-flex}
.dory-pill{background:transparent;border:1px solid transparent;border-radius:5px;padding:3px 7px;font-family:var(--mono);font-size:10px;font-weight:700;color:var(--muted);line-height:1.1}
.dory-pill:hover{color:var(--fg);background:var(--surface)}
.dory-pill.on{background:var(--acc-bg);border-color:var(--acc-bd);color:var(--acc)}
.dory-pill.think.on{background:rgba(103,178,255,.14);border-color:var(--blue-bd);color:var(--blue)}
.dory-sep{width:1px;height:14px;background:var(--line2);margin:0 1px}
.dory-chk{display:flex;align-items:center;gap:7px;font-family:var(--mono);font-size:10.5px;color:var(--fg);cursor:pointer}
.dory-chk input{accent-color:var(--acc);width:14px;height:14px;margin:0}

.hud{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:6px}
.stat{background:rgba(7,10,14,.85);border:1px solid var(--line);border-radius:7px;padding:5px 8px;min-width:0;position:relative;overflow:hidden}
.stat .k{font-family:var(--mono);font-size:9px;color:var(--dim);text-transform:uppercase;letter-spacing:.6px;display:flex;justify-content:space-between;gap:4px}
.stat .v{font-family:var(--mono);font-size:11.5px;font-weight:700;color:var(--fg);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-top:2px}
.stat .v.acc{color:var(--acc)}
.stat .v.blue{color:var(--blue)}
.stat .v.amber{color:var(--amber)}
.stat .v.dim{color:var(--dim)}
.stat .s{font-family:var(--mono);font-size:8.5px;color:var(--dim);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.vram-bar{position:absolute;left:0;bottom:0;height:2px;background:var(--acc);transition:width .25s ease;width:0%}
.stat.hit{border-color:var(--acc-bd);background:rgba(78,242,176,.06)}

/* Chat Timeline */
#chat{flex:1;overflow-y:auto;overflow-x:hidden;padding:18px 16px 20px;display:flex;flex-direction:column;gap:14px;width:100%;max-width:960px;margin:0 auto;-webkit-overflow-scrolling:touch}
.hero{margin:auto;text-align:center;max-width:560px;padding:24px 12px;display:flex;flex-direction:column;align-items:center;gap:14px}
.hero-badge{width:54px;height:54px;border-radius:14px;background:var(--acc-bg);border:1px solid var(--acc-bd);display:flex;align-items:center;justify-content:center;box-shadow:0 0 36px rgba(78,242,176,.12)}
.hero h1{margin:0;font-family:var(--mono);font-size:20px;letter-spacing:1.2px;color:var(--fg)}
.hero p{margin:0;font-size:13px;color:var(--muted);line-height:1.5}
.hero-chips{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;width:100%;margin-top:4px}
.chip{background:var(--panel);border:1px solid var(--line2);border-radius:9px;padding:9px 11px;text-align:left;font-size:12px;color:var(--fg);transition:border-color .15s,background .15s}
.chip:hover{border-color:var(--acc-bd);background:var(--surface)}
.chip span{display:block;font-family:var(--mono);font-size:9.5px;color:var(--acc);margin-bottom:3px;text-transform:uppercase;letter-spacing:.5px}

.msg{border-radius:11px;padding:11px 14px;line-height:1.56;font-size:13.8px;max-width:100%;position:relative;border:1px solid var(--line)}
.msg.user{background:#112031;border-color:#243e5a;align-self:flex-end;max-width:min(86%,740px);min-width:140px}
.msg.assistant{background:var(--panel);border-color:var(--line);align-self:flex-start;width:100%}
.msg-head{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px}
.msg-role{display:flex;align-items:center;gap:6px;font-family:var(--mono);font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.7px;color:var(--muted)}
.msg.assistant .msg-role{color:var(--acc)}
.msg-time{font-weight:400;color:var(--dim)}
.msg-tools{display:flex;align-items:center;gap:4px;flex-wrap:wrap}
.tbtn{background:var(--surface);border:1px solid var(--line);border-radius:5px;padding:2.5px 7px;font-family:var(--mono);font-size:10px;color:var(--muted)}
.tbtn:hover{border-color:var(--line2);color:var(--fg);background:var(--surface2)}
.tbtn.ok{color:var(--acc);border-color:var(--acc-bd);background:var(--acc-bg)}
.tbtn.danger:hover{color:var(--red);border-color:var(--red-bd);background:var(--red-bg)}

.user-text{white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word;font-size:13.5px}
.edit-box{width:100%;display:flex;flex-direction:column;gap:7px;margin-top:4px}
.edit-box textarea{width:100%;min-height:80px;background:var(--bg);border:1px solid var(--acc-bd);border-radius:7px;padding:8px 10px;font-family:var(--mono);font-size:13px;resize:vertical}
.edit-acts{display:flex;justify-content:flex-end;gap:6px}

/* Reasoning / Channel Drawers */
.drawers{display:flex;flex-direction:column;gap:7px;margin-bottom:9px}
details.ch-box{border:1px solid var(--blue-bd);border-radius:8px;background:rgba(12,20,30,.75);overflow:hidden}
details.ch-box.commentary{border-color:var(--amber-bd);background:rgba(30,22,10,.35)}
details.ch-box summary{
  list-style:none;padding:6px 10px;font-family:var(--mono);font-size:10.8px;color:var(--blue);
  cursor:pointer;user-select:none;display:flex;align-items:center;justify-content:space-between;gap:8px
}
details.ch-box.commentary summary{color:var(--amber)}
details.ch-box summary::-webkit-details-marker{display:none}
.ch-left{display:flex;align-items:center;gap:6px;min-width:0}
.ch-chev{display:inline-block;transition:transform .15s;font-size:9px}
details.ch-box[open] .ch-chev{transform:rotate(90deg)}
.ch-stats{color:var(--dim);font-size:10px;white-space:nowrap}
.ch-body{padding:9px 11px;border-top:1px solid rgba(103,178,255,.18);font-family:var(--mono);font-size:11.5px;color:#9bb0c7;white-space:pre-wrap;overflow-wrap:anywhere;max-height:320px;overflow-y:auto;line-height:1.48}
details.ch-box.commentary .ch-body{border-top-color:rgba(240,179,87,.22);color:#d7bf95}

/* Markdown Body */
.md{overflow-wrap:anywhere;word-break:break-word;font-size:13.8px;line-height:1.58;color:var(--fg)}
.md > *:first-child{margin-top:0}
.md > *:last-child{margin-bottom:0}
.md p{margin:.55em 0}
.md h1,.md h2,.md h3,.md h4,.md h5,.md h6{margin:.9em 0 .4em;line-height:1.25;font-weight:700;color:#f2f6fb}
.md h1{font-size:1.35em;border-bottom:1px solid var(--line);padding-bottom:4px}
.md h2{font-size:1.18em;border-bottom:1px solid var(--line);padding-bottom:3px}
.md h3{font-size:1.05em;color:var(--acc)}
.md h4,.md h5,.md h6{font-size:.96em;color:var(--muted)}
.md ul,.md ol{margin:.45em 0;padding-left:1.5em}
.md li{margin:.2em 0}
.md blockquote{margin:.6em 0;padding:4px 12px;border-left:3px solid var(--acc-bd);background:rgba(78,242,176,.04);color:#b8c7d9;border-radius:0 6px 6px 0}
.md hr{border:0;border-top:1px solid var(--line2);margin:.9em 0}
.md a{color:var(--blue);text-decoration:underline;text-decoration-color:rgba(103,178,255,.4);text-underline-offset:2px}
.md a:hover{color:#91c9ff}
.md code.ic{font-family:var(--mono);font-size:.87em;background:#16202d;border:1px solid #223244;border-radius:4px;padding:1px 5px;color:#b7f6db}
.md del{color:var(--dim)}
.tbl-wrap{overflow-x:auto;margin:.65em 0;border:1px solid var(--line2);border-radius:8px}
.md table{border-collapse:collapse;width:100%;font-size:12.5px}
.md th,.md td{border-bottom:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top;word-break:normal;overflow-wrap:normal;white-space:nowrap}
.md th{background:var(--surface);font-family:var(--mono);font-size:11px;color:var(--acc);font-weight:700}
.md tr:last-child td{border-bottom:0}

/* Code Blocks */
.code-wrap{margin:.7em 0;border:1px solid var(--line2);border-radius:9px;overflow:hidden;background:#080c12}
.code-head{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:5px 10px;background:#0f1722;border-bottom:1px solid var(--line)}
.code-lang{font-family:var(--mono);font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.6px;color:var(--acc)}
.code-copy{background:var(--surface);border:1px solid var(--line2);border-radius:5px;padding:2.5px 9px;font-family:var(--mono);font-size:10px;font-weight:700;color:var(--fg)}
.code-copy:hover{border-color:var(--acc-bd);color:var(--acc)}
.code-copy.ok{background:var(--acc-bg);border-color:var(--acc-bd);color:var(--acc)}
.code-pre{margin:0;padding:11px 12px;overflow-x:auto;font-family:var(--mono);font-size:12.2px;line-height:1.5;color:#dbe6f2;tab-size:4}
.tk-cm{color:#647a91;font-style:italic}
.tk-st{color:#8ce99a}
.tk-kw{color:#ff7b9c;font-weight:600}
.tk-num{color:#f6c177}
.tk-pp{color:#c099ff}
.tk-tp{color:#67d5ff}
.tk-fn{color:#67b4ff}
.tk-op{color:#94adc7}

.mfoot{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-top:9px;padding-top:7px;border-top:1px solid var(--line);font-family:var(--mono);font-size:10.3px;color:var(--muted)}
.mfoot .live{color:var(--acc)}
.mfoot .err{color:var(--red)}
.cursor{display:inline-block;width:7px;height:13px;background:var(--acc);margin-left:2px;vertical-align:-2px;animation:blink 1s steps(2,start) infinite}
@keyframes blink{to{visibility:hidden}}

/* Drag overlay */
.drop-ov{display:none;position:absolute;inset:0;background:rgba(7,10,14,.86);border:2px dashed var(--acc);margin:8px;border-radius:12px;z-index:35;align-items:center;justify-content:center;flex-direction:column;gap:8px;color:var(--acc);font-family:var(--mono);font-size:14px;font-weight:700;pointer-events:none}
.drop-ov.show{display:flex}

/* Composer */
.composer{
  padding:8px 14px max(10px,env(safe-area-inset-bottom));border-top:1px solid var(--line);
  background:rgba(12,17,24,.96);flex-shrink:0;z-index:10
}
.comp-inner{max-width:960px;margin:0 auto;display:flex;flex-direction:column;gap:6px}
.att-row{display:none;flex-wrap:wrap;gap:6px}
.att-row.show{display:flex}
.att-chip{display:inline-flex;align-items:center;gap:6px;background:var(--surface);border:1px solid var(--line2);border-radius:6px;padding:3px 8px;font-family:var(--mono);font-size:10.5px;color:var(--fg);max-width:260px}
.att-chip .an{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.att-chip .as{color:var(--dim)}
.att-chip button{background:transparent;border:0;color:var(--dim);padding:0 2px;font-size:13px;line-height:1}
.att-chip button:hover{color:var(--red)}
.att-thumb{width:28px;height:28px;object-fit:cover;border-radius:4px;border:1px solid var(--line2);flex-shrink:0} /* [v2.0-vision] */
.bar{display:flex;align-items:flex-end;gap:8px}
#inp{
  flex:1;min-width:0;background:var(--bg);color:var(--fg);border:1px solid var(--line2);
  border-radius:9px;padding:10px 12px;font-size:14px;line-height:1.4;resize:none;
  min-height:42px;max-height:180px;outline:none
}
#inp:focus{border-color:var(--acc-bd);box-shadow:0 0 0 2px rgba(78,242,176,.08)}
.send-btn{background:var(--acc);color:#06110d;border:0;border-radius:9px;padding:0 16px;height:42px;font-family:var(--mono);font-size:12.5px;font-weight:800;flex-shrink:0}
.send-btn:hover{filter:brightness(1.07)}
.send-btn:disabled{opacity:.45;cursor:not-allowed}
.stop-btn{background:var(--red);color:#fff;border:0;border-radius:9px;padding:0 14px;height:42px;font-family:var(--mono);font-size:12.5px;font-weight:800;flex-shrink:0;display:none}
.att-btn{background:var(--surface);border:1px solid var(--line2);border-radius:9px;height:42px;width:42px;display:inline-flex;align-items:center;justify-content:center;color:var(--muted);flex-shrink:0}
.att-btn:hover{border-color:var(--acc-bd);color:var(--acc)}
.comp-hint{display:flex;justify-content:space-between;align-items:center;font-family:var(--mono);font-size:9.5px;color:var(--dim)}

/* Right Tactical Controls Drawer */
.drawer{
  position:fixed;top:0;right:0;width:min(var(--drawer-w),92vw);height:100dvh;
  background:var(--panel);border-left:1px solid var(--line2);z-index:60;
  transform:translateX(100%);transition:transform .2s ease;display:flex;flex-direction:column;
  box-shadow:-12px 0 36px rgba(0,0,0,.55)
}
.drawer.open{transform:translateX(0)}
.dr-head{
  padding:max(12px,env(safe-area-inset-top)) 14px 12px;border-bottom:1px solid var(--line);
  display:flex;align-items:center;justify-content:space-between;flex-shrink:0
}
.dr-title{font-family:var(--mono);font-size:12px;font-weight:800;letter-spacing:.8px;color:var(--acc);text-transform:uppercase}
.dr-body{flex:1;overflow-y:auto;padding:12px 14px max(16px,env(safe-area-inset-bottom));display:flex;flex-direction:column;gap:14px}
.ctl-grp{background:var(--panel2);border:1px solid var(--line);border-radius:9px;padding:10px 11px;display:flex;flex-direction:column;gap:9px}
.ctl-lbl{display:flex;align-items:center;justify-content:space-between;font-family:var(--mono);font-size:10px;font-weight:700;letter-spacing:.6px;text-transform:uppercase;color:var(--muted)}
.ctl-val{color:var(--acc);font-weight:700}
.seg{display:grid;grid-template-columns:repeat(5,1fr);gap:4px}
.seg button{background:var(--bg);border:1px solid var(--line2);border-radius:6px;padding:6px 2px;font-family:var(--mono);font-size:10px;font-weight:700;color:var(--muted)}
.seg button.on{background:var(--acc-bg);border-color:var(--acc-bd);color:var(--acc)}
.seg-note{font-family:var(--mono);font-size:9.5px;color:var(--dim);line-height:1.4}
.slider-row{display:flex;flex-direction:column;gap:4px}
input[type=range]{width:100%;accent-color:var(--acc);cursor:pointer;margin:0}
.num-in,.sel-in,.sys-in{
  background:var(--bg);border:1px solid var(--line2);border-radius:6px;
  padding:6px 8px;font-family:var(--mono);font-size:12px;color:var(--fg);width:100%
}
.sys-in{min-height:110px;resize:vertical;line-height:1.45;font-size:11.5px}
.preset-row{display:grid;grid-template-columns:repeat(2,1fr);gap:5px}
.preset-row button{background:var(--bg);border:1px solid var(--line2);border-radius:6px;padding:5px 6px;font-family:var(--mono);font-size:10px;color:var(--muted)}
.preset-row button.on,.preset-row button:hover{border-color:var(--acc-bd);color:var(--acc);background:var(--acc-bg)}
.dr-acts{display:flex;flex-direction:column;gap:6px}

/* LoRA Stack Picker & Image Studio [v2.2-lora-api] */
.lora-list{display:flex;flex-direction:column;gap:6px;max-height:210px;overflow-y:auto;padding-right:2px}
.lora-item{background:var(--bg);border:1px solid var(--line);border-radius:7px;padding:7px 8px;display:flex;flex-direction:column;gap:5px}
.lora-item.on{border-color:var(--acc-bd);background:rgba(78,242,176,.06)}
.lora-top{display:flex;align-items:center;gap:6px;min-width:0}
.lora-top input[type=checkbox]{accent-color:var(--acc);width:14px;height:14px;margin:0;flex-shrink:0;cursor:pointer}
.lora-name{font-family:var(--mono);font-size:10.8px;font-weight:600;color:var(--fg);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;flex:1}
.lora-meta{display:flex;align-items:center;gap:4px;flex-wrap:wrap;font-family:var(--mono);font-size:9px;color:var(--dim)}
.lora-sl-row{display:flex;align-items:center;gap:7px}
.lora-sl-row input[type=range]{flex:1}
.lora-sc-val{font-family:var(--mono);font-size:10px;font-weight:700;color:var(--acc);min-width:34px;text-align:right}
.lora-acts{display:grid;grid-template-columns:1fr auto;gap:6px}
.img-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.img-ref-row{display:flex;align-items:center;gap:6px;min-width:0}
.img-ref-lbl{font-family:var(--mono);font-size:9.5px;color:var(--dim);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;flex:1}
.img-preview{display:none;flex-direction:column;gap:6px;margin-top:2px}
.img-preview.show{display:flex}
.img-preview img{width:100%;height:auto;border-radius:7px;border:1px solid var(--line2);background:#05070b}

/* Toast */
.toast{
  position:fixed;bottom:76px;left:50%;transform:translateX(-50%) translateY(10px);
  background:#111d29;border:1px solid var(--acc-bd);color:var(--fg);border-radius:8px;
  padding:8px 14px;font-family:var(--mono);font-size:11.5px;opacity:0;pointer-events:none;
  transition:opacity .2s,transform .2s;z-index:80;box-shadow:0 8px 28px rgba(0,0,0,.5);max-width:90vw;text-align:center
}
.toast.show{opacity:1;transform:translateX(-50%) translateY(0)}
.toast.err{border-color:var(--red-bd);color:#ffbaba}

/* Responsive */
@media(max-width:960px){
  .hud{grid-template-columns:repeat(3,minmax(0,1fr))}
  .sidebar{position:fixed;top:0;left:0;height:100dvh;margin-left:0!important;transform:translateX(-100%);box-shadow:12px 0 36px rgba(0,0,0,.55)}
  .app.sb-mobile-open .sidebar{transform:translateX(0)}
}
@media(max-width:600px){
  header{padding:max(8px,env(safe-area-inset-top)) 10px 8px}
  #chat{padding:12px 10px 14px}
  .composer{padding:7px 10px max(8px,env(safe-area-inset-bottom))}
  #inp,.sys-in,.num-in,.sel-in{font-size:16px}
  .hero-chips{grid-template-columns:1fr}
  .model-chip .mc-q{display:none}
  .comp-hint{display:none}
  .msg{padding:9px 11px}
}
</style>
</head>
<body>
<div class="app" id="app">
  <div class="scrim" id="scrim"></div>

  <!-- Left Sidebar -->
  <aside class="sidebar" id="sidebar">
    <div class="sb-head">
      <div class="logo">
        <div class="logo-mark">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#4ef2b0" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L3 7v10l9 5 9-5V7z"/><path d="M8 12l4-4 4 4-4 4z"/></svg>
        </div>
        <div class="logo-txt">
          <span class="logo-title">BLACKADDER</span>
          <span class="logo-sub">v2.7 · VULKAN 1.2</span>
        </div>
      </div>
      <button class="icon-btn acc" id="newChatBtn" type="button" title="New Chat">+ New</button>
    </div>

    <div class="sb-section">
      <div class="sec-row">
        <span class="sec-lbl">Models (Hot Switch)</span>
        <button class="icon-btn" id="refreshModelsBtn" type="button" title="Rescan models">↻</button>
      </div>
      <div class="switch-bar" id="switchBar"><span class="spin"></span><span id="switchTxt">Switching model...</span></div>
      <div class="model-list" id="modelList"><div class="model-group">Scanning...</div></div>
    </div>

    <div class="sb-section" style="padding:8px 12px 4px;border-bottom:0">
      <div class="sec-row">
        <span class="sec-lbl">Chats</span>
        <span class="sec-lbl" id="chatCount">0</span>
      </div>
    </div>
    <div class="sb-chats" id="chatList"></div>

    <div class="sb-foot">
      <div class="exp-row">
        <button class="icon-btn" id="expMdBtn" type="button">Export .md</button>
        <button class="icon-btn" id="expJsonBtn" type="button">Export .json</button>
      </div>
      <div class="credit">Based on 1picassoai/orochi (AGPL-3.0)<br>Pure C++17 · Vulkan 1.2 · 0% Python · 0% CUDA</div>
    </div>
  </aside>

  <!-- Main Workspace -->
  <div class="main" id="mainPane">
    <div class="drop-ov" id="dropOv">
      <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 3v12"/><path d="M7 8l5-5 5 5"/><path d="M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2"/></svg>
      <span>Drop text or code file to attach</span>
    </div>

    <header>
      <div class="top-row">
        <div class="top-left">
          <button class="icon-btn" id="sbToggle" type="button" title="Toggle sidebar" aria-label="Toggle sidebar">☰</button>
          <div class="model-chip" id="modelChip">
            <span class="m-dot" style="background:var(--acc)"></span>
            <span class="mc-name" id="mname">Connecting...</span>
            <span class="mc-q" id="mquant"></span>
            <span class="badge warm" id="mcache" style="display:none">WARM</span>
            <span class="badge info" id="mlora" style="display:none"></span>
          </div>
        </div>
        <div class="top-right" style="display:flex;align-items:center;gap:6px">
          <div class="dory-bar" id="doryBar" title="Dory2 Dynamic Loop Depth &amp; Thinking">
            <button class="dory-pill" type="button" data-dk="1" title="Fast K=1">K=1</button>
            <button class="dory-pill on" type="button" data-dk="2" title="Balanced K=2">K=2</button>
            <button class="dory-pill" type="button" data-dk="4" title="Deep K=4">K=4</button>
            <span class="dory-sep"></span>
            <button class="dory-pill think" type="button" id="doryThinkPill" title="Toggle <think> reasoning">THINK</button>
          </div>
          <button class="icon-btn acc" id="ctlToggle" type="button" title="Tactical Controls">
            <span id="ctlSummary">HIGH · 8</span>
          </button>
        </div>
      </div>

      <div class="hud">
        <div class="stat"><div class="k"><span>Decode</span></div><div class="v acc" id="s_tps">ready</div><div class="s" id="s_tok">0 tok</div></div>
        <div class="stat"><div class="k"><span>Prefill</span></div><div class="v" id="s_pf">--</div><div class="s" id="s_pf_ms">idle</div></div>
        <div class="stat"><div class="k"><span>VRAM</span></div><div class="v acc" id="s_vram">...</div><div class="s" id="s_vram_tot">--</div><div class="vram-bar" id="vramBar"></div></div>
        <div class="stat"><div class="k"><span>KV / CTX</span></div><div class="v blue" id="s_ctx">--</div><div class="s" id="s_kv">--</div></div>
        <div class="stat"><div class="k"><span>--spec</span></div><div class="v dim" id="s_spec">OFF</div><div class="s" id="s_spec_s">inactive</div></div>
        <div class="stat" id="c_cache"><div class="k"><span>Prefix Cache</span></div><div class="v dim" id="s_cache">IDLE</div><div class="s" id="s_st">READY</div></div>
      </div>
    </header>

    <main id="chat"></main>

    <div class="composer">
      <div class="comp-inner">
        <div class="att-row" id="attRow"></div>
        <form class="bar" id="f">
          <input type="file" id="fileIn" multiple style="display:none">
          <button class="att-btn" id="attBtn" type="button" title="Attach text or code file" aria-label="Attach file">
            <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"/></svg>
          </button>
          <textarea id="inp" rows="1" placeholder="Message BLACKADDER..."></textarea>
          <button class="send-btn" id="btn" type="submit">Send</button>
          <button class="stop-btn" id="stp" type="button">Stop</button>
        </form>
        <div class="comp-hint">
          <span>Enter to send · Shift+Enter newline · Drag &amp; drop text/code files <span id="visHint" style="display:none">· Paste/drop images</span></span>
          <span id="gpuLbl"></span>
        </div>
      </div>
    </div>
  </div>

  <!-- Right Tactical Controls Drawer -->
  <aside class="drawer" id="drawer">
    <div class="dr-head">
      <span class="dr-title">Tactical Controls</span>
      <button class="icon-btn" id="drClose" type="button">✕</button>
    </div>
    <div class="dr-body">
      <div class="ctl-grp" id="doryGrp" style="display:none">
        <div class="ctl-lbl"><span>Dory2 Steering</span><span class="ctl-val" id="doryVal">K=2 · FAST</span></div>
        <div class="seg" id="doryKSeg" style="grid-template-columns:repeat(4,1fr)">
          <button type="button" data-dk="1">K=1</button>
          <button type="button" data-dk="2">K=2</button>
          <button type="button" data-dk="3">K=3</button>
          <button type="button" data-dk="4">K=4</button>
        </div>
        <label class="dory-chk"><input type="checkbox" id="doryThinkChk"> Enable &lt;think&gt; reasoning</label>
        <div class="slider-row">
          <div class="ctl-lbl"><span>Think Budget</span><span class="ctl-val" id="doryTbVal">2048</span></div>
          <select class="sel-in" id="doryTbSel">
            <option value="0">Unlimited (0)</option>
            <option value="512">512 tok</option>
            <option value="1024">1024 tok</option>
            <option value="2048" selected>2048 tok (Optimal)</option>
            <option value="4096">4096 tok</option>
          </select>
        </div>
        <label class="dory-chk"><input type="checkbox" id="doryLoopExitChk" checked> Auto-exit &lt;think&gt; scratchpad loops</label>
        <div class="seg-note">K=2 NoThink: fast chat &amp; tools · K=4 NoThink: cyber &amp; code · K=2 + Think (2048): deep math.</div>
      </div>

      <div class="ctl-grp" id="rsGrp">
        <div class="ctl-lbl"><span>Reasoning Strength</span><span class="ctl-val" id="rsVal">HIGH · 8</span></div>
        <div class="seg" id="rsSeg">
          <button type="button" data-rs="off">OFF</button>
          <button type="button" data-rs="low">LOW</button>
          <button type="button" data-rs="med">MED</button>
          <button type="button" data-rs="high">HIGH</button>
          <button type="button" data-rs="xhigh">XHIGH</button>
        </div>
        <div class="seg-note" id="rsNote">Maps to think=true + "Reasoning strength: 8." (Muse) or think toggle (Qwen/Gemma 4).</div>
      </div>

      <div class="ctl-grp">
        <div class="slider-row">
          <div class="ctl-lbl"><span>Temperature</span><span class="ctl-val" id="tempVal">0.60</span></div>
          <input type="range" id="tempRng" min="0" max="2" step="0.05" value="0.6">
        </div>
        <div class="slider-row">
          <div class="ctl-lbl"><span>Top-P</span><span class="ctl-val" id="topPVal">0.95</span></div>
          <input type="range" id="topPRng" min="0.1" max="1" step="0.05" value="0.95">
        </div>
        <div class="slider-row">
          <div class="ctl-lbl"><span>Max Tokens</span><span class="ctl-val" id="maxTokVal">8192</span></div>
          <select class="sel-in" id="maxTokSel">
            <option value="512">512</option>
            <option value="1024">1024</option>
            <option value="2048">2048</option>
            <option value="4096">4096</option>
            <option value="8192" selected>8192</option>
            <option value="16384">16384</option>
            <option value="32768">32768</option>
          </select>
        </div>
        <button class="icon-btn" id="resetDefBtn" type="button">Reset to Model Defaults</button>
      </div>

      <div class="ctl-grp" id="loraGrp">
        <div class="ctl-lbl">
          <span>LoRA Stack</span>
          <span style="display:inline-flex;align-items:center;gap:6px">
            <span class="ctl-val" id="loraCnt">0 selected</span>
            <button class="icon-btn" id="refreshLorasBtn" type="button" title="Rescan /v1/loras" style="padding:2px 6px">↻</button>
          </span>
        </div>
        <div class="lora-list" id="loraList"><div class="seg-note">Scanning /v1/loras...</div></div>
        <div class="lora-acts">
          <button class="icon-btn acc" id="applyLorasBtn" type="button">Apply to LLM</button>
          <button class="icon-btn" id="clearLorasBtn" type="button">Clear</button>
        </div>
        <div class="seg-note" id="loraActiveNote">Active LLM LoRAs: none</div>
      </div>

      <div class="ctl-grp" id="imgGenGrp">
        <div class="ctl-lbl">
          <span>Image Studio</span>
          <span class="badge mut" id="imgArchBadge">OFF</span>
        </div>
        <textarea class="sys-in" id="imgPrompt" style="min-height:62px" placeholder="Image prompt (applies selected LoRA stack above)..."></textarea>
        <div class="img-grid">
          <select class="sel-in" id="imgSizeSel" title="Image size">
            <option value="512x512">512×512</option>
            <option value="768x768">768×768</option>
            <option value="1024x1024" selected>1024×1024</option>
            <option value="1024x576">1024×576</option>
            <option value="576x1024">576×1024</option>
            <option value="768x512">768×512</option>
          </select>
          <input type="number" class="num-in" id="imgStepsIn" min="1" max="100" placeholder="Steps (auto)">
          <input type="number" class="num-in" id="imgSeedIn" min="0" value="42" placeholder="Seed">
          <input type="number" class="num-in" id="imgStrengthIn" min="0.05" max="1" step="0.05" value="0.75" placeholder="I2I str">
        </div>
        <div class="img-ref-row">
          <input type="file" id="imgRefIn" accept="image/*" style="display:none">
          <button class="icon-btn" id="imgRefBtn" type="button">Ref Image</button>
          <span class="img-ref-lbl" id="imgRefLbl">No I2I ref</span>
          <button class="icon-btn" id="imgRefClr" type="button" style="display:none;padding:3px 6px">✕</button>
        </div>
        <button class="icon-btn acc" id="imgGenBtn" type="button" disabled>Generate Image</button>
        <div class="img-preview" id="imgPreviewWrap"></div>
      </div>

      <div class="ctl-grp">
        <div class="ctl-lbl"><span>System Prompt Preset</span></div>
        <div class="preset-row" id="presetRow">
          <button type="button" data-preset="default">Default</button>
          <button type="button" data-preset="security">Security Audit</button>
          <button type="button" data-preset="systems">Systems C++/Vk</button>
          <button type="button" data-preset="concise">Concise</button>
        </div>
        <textarea class="sys-in" id="sysPrompt" placeholder="Optional system prompt..."></textarea>
      </div>

      <div class="ctl-grp dr-acts">
        <div class="ctl-lbl"><span>Session Actions</span></div>
        <button class="icon-btn" id="drExpMd" type="button">Export Chat as Markdown</button>
        <button class="icon-btn" id="drExpJson" type="button">Export Chat as JSON</button>
        <button class="icon-btn" id="resetSrvBtn" type="button">Reset Server KV Cache</button>
        <button class="icon-btn" id="clearChatBtn" type="button" style="color:var(--red);border-color:var(--red-bd)">Clear Active Chat</button>
      </div>
    </div>
  </aside>
</div>
<div class="toast" id="toast"></div>

<script>
(() => {
  'use strict';

  const LS_CHATS = 'blackadder_chats_v1';
  const LS_CFG   = 'blackadder_cfg_v1';
  const LS_ACTIVE= 'blackadder_active_v1';
  const LS_JOB   = 'blackadder_job_v1';
  const LS_KEY   = 'blackadder_api_key_v1';
  const MAX_ATT_BYTES = 512 * 1024;
  function authHeaders(extra) {
    const h = Object.assign({}, extra || {});
    try {
      const k = sessionStorage.getItem(LS_KEY) || localStorage.getItem(LS_KEY) || '';
      if (k) h['Authorization'] = 'Bearer ' + k;
    } catch (_) {}
    return h;
  }
  async function apiFetch(url, opts) {
    const o = Object.assign({}, opts || {});
    o.headers = authHeaders(o.headers);
    let r = await fetch(url, o);
    if (r.status === 401) {
      const k = prompt('BLACKADDER API key required:');
      if (k !== null && k.trim()) {
        try { sessionStorage.setItem(LS_KEY, k.trim()); } catch (_) {}
        o.headers = authHeaders((opts && opts.headers) || {});
        r = await fetch(url, o);
      }
    }
    return r;
  }

  const RS_MAP = {
    off:   { level: 0,  think: false, label: 'OFF · 0' },
    low:   { level: 2,  think: true,  label: 'LOW · 2' },
    med:   { level: 5,  think: true,  label: 'MED · 5' },
    high:  { level: 8,  think: true,  label: 'HIGH · 8' },
    xhigh: { level: 10, think: true,  label: 'XHIGH · 10' }
  };

  const SYS_PRESETS = {
    default:  '',
    security: 'You are a rigorous defensive security engineer and source auditor. Focus on exact file:line root causes, broken invariants, preconditions, bounded impact, and clean remediation diffs. Mark confirmed facts vs assumptions explicitly.',
    systems:  'You are a senior C++17, Linux, and Vulkan 1.2 systems engineer. Prioritize exact memory/alignment layout, subgroup wave semantics, zero-leak RAII, cache locality, and minimal deterministic code without fluff.',
    concise:  'Answer directly and concisely. Lead with the conclusion or code, skip filler, and state assumptions in one line.'
  };

  const $ = id => document.getElementById(id);
  const app = $('app'), scrim = $('scrim'), sidebar = $('sidebar'), drawer = $('drawer');
  const chatEl = $('chat'), inp = $('inp'), btn = $('btn'), stp = $('stp');
  const attRow = $('attRow'), fileIn = $('fileIn'), dropOv = $('dropOv'), toastEl = $('toast');
  const sTps = $('s_tps'), sTok = $('s_tok'), sPf = $('s_pf'), sPfMs = $('s_pf_ms');
  const sVram = $('s_vram'), sVramTot = $('s_vram_tot'), vramBar = $('vramBar');
  const sCtx = $('s_ctx'), sKv = $('s_kv'), sSpec = $('s_spec'), sSpecS = $('s_spec_s');
  const cCache = $('c_cache'), sCache = $('s_cache'), sSt = $('s_st');
  const mname = $('mname'), mquant = $('mquant'), mcache = $('mcache'), mlora = $('mlora'), gpuLbl = $('gpuLbl');
  const modelListEl = $('modelList'), switchBar = $('switchBar'), switchTxt = $('switchTxt');
  const chatListEl = $('chatList'), chatCountEl = $('chatCount'), ctlSummary = $('ctlSummary');
  const loraListEl = $('loraList'), loraCntEl = $('loraCnt'), loraActiveNote = $('loraActiveNote');
  const applyLorasBtn = $('applyLorasBtn'), clearLorasBtn = $('clearLorasBtn');
  const imgArchBadge = $('imgArchBadge'), imgPromptEl = $('imgPrompt'), imgSizeSel = $('imgSizeSel');
  const imgStepsIn = $('imgStepsIn'), imgSeedIn = $('imgSeedIn'), imgStrengthIn = $('imgStrengthIn');
  const imgRefIn = $('imgRefIn'), imgRefLbl = $('imgRefLbl'), imgRefClr = $('imgRefClr');
  const imgGenBtn = $('imgGenBtn'), imgPreviewWrap = $('imgPreviewWrap');

  let state = {
    chats: [],
    activeId: '',
    cfg: { rs: 'high', temp: 0.6, top_p: 0.95, max_tokens: 8192, preset: 'default', sys: '', dory_loops: 2, dory_think: false, dory_think_budget: 2048, dory_loop_exit: true },
    health: { max_ctx: 32768, default_temp: 0.6, default_top_p: 0.95, supports_muse_rs: false, supports_thinking: true, is_dory2: false, dory_loops: 0, dory_max_loops: 4, default_think_budget: 0, default_think_loop_exit: false, vram_total_gib: 16, loras: [], loras_enabled: false, image_gen_enabled: false, image_arch: '' },
    attachments: [],
    images: [], /* [v2.0-vision] */
    visionEnabled: false,
    lorasCatalog: [], /* [v2.2-lora-api] */
    lorasConfigured: false,
    loraSel: new Map(), /* name -> { enabled, scale } */
    loraSelTouched: false,
    imgGenRunning: false,
    imgRefDataUrl: '',
    imgRefName: '',
    activeJob: 0,
    activeMsgId: '',
    activeThinkStarted: false,
    pollTimer: null,
    switching: false,
    switchTimer: null,
    editingMsgId: '',
    drawerOpenState: new Map(), // key: msgId + ':' + idx -> bool
    toastTimer: null
  };

  function lsGet(k, fb) { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : fb; } catch (_) { return fb; } }
  function lsSet(k, v)  { try { localStorage.setItem(k, JSON.stringify(v)); } catch (_) {} }
  function lsDel(k)     { try { localStorage.removeItem(k); } catch (_) {} }
  function uid()        { return Date.now().toString(36) + Math.random().toString(36).slice(2, 7); }

  function toast(msg, isErr) {
    toastEl.textContent = String(msg || '');
    toastEl.classList.toggle('err', !!isErr);
    toastEl.classList.add('show');
    if (state.toastTimer) clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => toastEl.classList.remove('show'), 2600);
  }

  function escHtml(s) {
    return String(s).replace(/[&<>"']/g, ch => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[ch]));
  }

  function fmtCtx(n) {
    if (!n || n <= 0) return '--';
    if (n >= 1048576) return (n / 1048576).toFixed(n % 1048576 ? 1 : 0) + 'M';
    if (n >= 1024) return Math.round(n / 1024) + 'K';
    return String(n);
  }
  function fmtKvMode(m) {
    if (m === 'kv_vault_vram') return 'KV-Vault';
    if (m === 'host_pcie_4bit') return 'Host PCIe 4b';
    return 'VRAM 4b';
  }
  function fmtBytes(b) {
    if (b < 1024) return b + ' B';
    if (b < 1048576) return (b / 1024).toFixed(1) + ' KB';
    return (b / 1048576).toFixed(2) + ' MB';
  }
  function fmtTime(ts) {
    try { return new Date(ts).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }); } catch (_) { return ''; }
  }
  function approxTok(s) { return s ? Math.max(1, Math.round(s.length / 4)) : 0; }
  function fmtNum(n) { try { return Number(n).toLocaleString(); } catch (_) { return String(n); } }

  function copyText(txt, btnEl, resetLabel) {
    const label = resetLabel || 'Copy';
    const done = () => {
      if (!btnEl) return;
      btnEl.textContent = 'Copied';
      btnEl.classList.add('ok');
      setTimeout(() => { btnEl.textContent = label; btnEl.classList.remove('ok'); }, 1500);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(txt).then(done).catch(() => fallbackCopy(txt, done));
    } else { fallbackCopy(txt, done); }
  }
  function fallbackCopy(txt, done) {
    const ta = document.createElement('textarea');
    ta.value = txt; ta.style.position = 'fixed'; ta.style.left = '-9999px';
    document.body.appendChild(ta); ta.focus(); ta.select();
    try { document.execCommand('copy'); done(); } catch (_) {}
    document.body.removeChild(ta);
  }

  /* =====================================================================
   * Multi-Family Reasoning / Channel Parser
   * Supports:
   *   - Muse-Glimmer: <|eom|><|start|>assistant to=user<|message|> (and to=self / to=commentary)
   *   - Pliny/LoRA:   <|eom|><|start|>assistant<|message|>
   *   - Qwen:         <think>...</think> (unclosed or bare closing)
   *   - Gemma 4:      <|channel>thought...<channel|> (unclosed or bare closing)
   * ===================================================================== */
  function stripPartialTail(s, isLive) {
    if (!isLive) return s;
    return s.replace(/(?:<\|eom\|>\s*)?<\|start\|>[^<]{0,48}$/i, '')
            .replace(/<\|(?:e|eo|eom|eot|s|st|sta|star|start|c|ch|cha|chan|chann|channe|channel|m|me|mes|mess|messa|messag|message)?$/i, '')
            .replace(/<\/(?:t|th|thi|thin|think)?$/i, '')
            .replace(/<c(?:h|ha|han|hann|hanne|channel|channel\|)?$/i, '');
  }

  function cleanCtlTail(s) {
    return s.replace(/(?:<\|eot\|>|<\|eom\|>|<\|end_of_text\|>|<\|im_end\|>|<turn\|>)\s*$/g, '');
  }

  function splitSubThink(txt, kindDefault, isLive) {
    const drawers = [];
    let rest = txt;
    // Handle explicit <think>...</think> and <|channel>thought...<channel|> blocks
    let pos = 0;
    let ansBuf = '';
    while (pos < rest.length) {
      const idxQOpen = rest.indexOf('<think>', pos);
      const idxQClose = rest.indexOf('</think>', pos);
      const idxGOpen = rest.indexOf('<|channel>thought', pos);
      const idxGClose = rest.indexOf('<channel|>', pos);

      // Bare closing tag (prompt pre-filled <think> or <|channel>thought) ONLY at start (pos === 0)
      const firstOpen = Math.min(idxQOpen >= 0 ? idxQOpen : Infinity, idxGOpen >= 0 ? idxGOpen : Infinity);
      const firstClose = Math.min(idxQClose >= 0 ? idxQClose : Infinity, idxGClose >= 0 ? idxGClose : Infinity);
      if (pos === 0 && firstClose < firstOpen && firstClose !== Infinity) {
        const preRaw = rest.slice(0, firstClose);
        const tickCount = (preRaw.match(/`/g) || []).length;
        if (tickCount % 2 === 0) {
          const isG = (idxGClose === firstClose);
          const tagLen = isG ? 10 : 8;
          const pre = preRaw.trim();
          if (pre) drawers.push({ kind: 'thought', label: 'Thought', text: pre, live: false });
          ansBuf = '';
          pos = firstClose + tagLen;
          continue;
        }
      }
      if (firstOpen === Infinity) {
        ansBuf += rest.slice(pos);
        break;
      }
      const isG = (idxGOpen === firstOpen);
      const openLen = isG ? 17 : 7;
      const closeTag = isG ? '<channel|>' : '</think>';
      const before = rest.slice(pos, firstOpen);
      if (kindDefault === 'answer') ansBuf += before;
      else if (before.trim()) drawers.push({ kind: kindDefault, label: kindDefault === 'commentary' ? 'Commentary' : 'Thought', text: before.trim(), live: false });
      const innerStart = firstOpen + openLen;
      const closeIdx = rest.indexOf(closeTag, innerStart);
      if (closeIdx >= 0) {
        const body = rest.slice(innerStart, closeIdx).trim();
        if (body) drawers.push({ kind: 'thought', label: 'Thought', text: body, live: false });
        pos = closeIdx + closeTag.length;
      } else {
        const body = rest.slice(innerStart).replace(/^\s+/, '');
        drawers.push({ kind: 'thought', label: 'Thought', text: body, live: !!isLive });
        pos = rest.length;
      }
    }
    return { drawers, rest: ansBuf };
  }

  function parseChannels(rawInput, opts) {
    const isLive = !!(opts && opts.live);
    const thinkStarted = !!(opts && opts.thinkStarted);
    let raw = stripPartialTail(String(rawInput || ''), isLive);
    raw = cleanCtlTail(raw);

    const museRe = /(?:<\|eom\|>\s*)?<\|start\|>\s*assistant(?:\s+to=([a-zA-Z0-9_-]+))?\s*<\|message\|>/g;
    const markers = [];
    let mm;
    while ((mm = museRe.exec(raw)) !== null) {
      markers.push({ start: mm.index, end: museRe.lastIndex, to: (mm[1] || 'user').toLowerCase() });
    }

    const drawers = [];
    let answerParts = [];
    let inThink = false;

    if (markers.length > 0) {
      const pre = raw.slice(0, markers[0].start);
      if (pre.trim()) {
        // Pre-marker text is reasoning if thinkStarted OR next marker delivers user/bare assistant response
        const firstTo = markers[0].to;
        const preIsThink = thinkStarted || firstTo === 'user' || firstTo === 'commentary';
        if (preIsThink) {
          const cleanedPre = pre.replace(/^(?:<think>|<\|channel>thought)\s*/, '').trim();
          if (cleanedPre) drawers.push({ kind: 'thought', label: 'Thought', text: cleanedPre, live: false });
        } else {
          answerParts.push(pre);
        }
      }
      for (let i = 0; i < markers.length; ++i) {
        const cur = markers[i];
        const segEnd = (i + 1 < markers.length) ? markers[i + 1].start : raw.length;
        const isLast = (i + 1 === markers.length);
        const body = raw.slice(cur.end, segEnd);
        if (cur.to === 'self') {
          if (body.trim() || (isLive && isLast)) {
            drawers.push({ kind: 'thought', label: 'Self Reasoning', text: body.trim(), live: isLive && isLast });
            if (isLive && isLast) inThink = true;
          }
        } else if (cur.to === 'commentary') {
          if (body.trim() || (isLive && isLast)) {
            drawers.push({ kind: 'commentary', label: 'Commentary', text: body.trim(), live: isLive && isLast });
            if (isLive && isLast) inThink = true;
          }
        } else {
          const sub = splitSubThink(body, 'answer', isLive && isLast);
          for (const d of sub.drawers) { drawers.push(d); if (d.live) inThink = true; }
          if (sub.rest) answerParts.push(sub.rest);
        }
      }
    } else {
      // No Muse markers — check Qwen / Gemma 4 or prompt-started thinking
      const hasClose = raw.indexOf('</think>') >= 0 || raw.indexOf('<channel|>') >= 0;
      const hasOpen  = raw.indexOf('<think>') >= 0 || raw.indexOf('<|channel>thought') >= 0;
      if (hasOpen || hasClose) {
        const sub = splitSubThink(raw, 'answer', isLive);
        for (const d of sub.drawers) { drawers.push(d); if (d.live) inThink = true; }
        if (sub.rest) answerParts.push(sub.rest);
      } else if (thinkStarted) {
        drawers.push({ kind: 'thought', label: 'Thought', text: raw.replace(/^\s+/, ''), live: isLive });
        inThink = isLive;
      } else {
        answerParts.push(raw);
      }
    }

    const answer = answerParts.join('').replace(/^\s+/, '');
    return { drawers, answer, inThink };
  }

  /* =====================================================================
   * Zero-Dependency, Single-Pass, 100% XSS-Safe Syntax Highlighter & Markdown
   * ===================================================================== */
  const KW_COMMON = new Set([
    'if','else','for','while','do','switch','case','default','break','continue','return','try','catch','finally','throw',
    'class','struct','union','enum','typedef','using','namespace','template','typename','public','private','protected',
    'virtual','override','final','const','constexpr','static','inline','extern','volatile','mutable','explicit','noexcept',
    'auto','register','sizeof','alignof','new','delete','this','true','false','nullptr','null','undefined','None','True','False',
    'def','lambda','pass','yield','async','await','import','from','as','export','extends','implements','interface','type',
    'let','var','function','fn','pub','impl','trait','match','mut','ref','move','where','unsafe','mod','use','package','func',
    'go','defer','chan','select','fallthrough','range','in','of','is','not','and','or','elif','except','raise','with','assert',
    'global','nonlocal','fi','then','done','esac','local','echo','layout','uniform','buffer','in','out','shared','discard',
    'SELECT','FROM','WHERE','INSERT','INTO','VALUES','UPDATE','SET','DELETE','CREATE','TABLE','INDEX','JOIN','LEFT','RIGHT',
    'ON','GROUP','BY','ORDER','LIMIT','AS','AND','OR','NOT','NULL','BEGIN','COMMIT','DROP','ALTER'
  ]);
  const TP_COMMON = new Set([
    'void','bool','char','short','int','long','float','double','unsigned','signed','size_t','ssize_t','ptrdiff_t',
    'int8_t','int16_t','int32_t','int64_t','uint8_t','uint16_t','uint32_t','uint64_t','uintptr_t',
    'string','std','vector','map','unordered_map','set','pair','tuple','optional','unique_ptr','shared_ptr',
    'uint','vec2','vec3','vec4','ivec2','ivec3','ivec4','uvec2','uvec3','uvec4','mat4','float16_t','f16vec4',
    'i8','i16','i32','i64','u8','u16','u32','u64','f32','f64','usize','isize','str','String','Vec','Option','Result',
    'dict','list','tuple','bytes','number','boolean','any','unknown','never','Promise','Array','Object','Map','Set'
  ]);

  function highlightCode(code, langRaw) {
    const lang = String(langRaw || '').toLowerCase();
    const isHashCm = /^(py|python|sh|bash|zsh|shell|yaml|yml|toml|makefile|make|cmake|rb|ruby|r|perl|conf|ini|dockerfile)$/.test(lang);
    const isDashCm = /^(sql|lua|haskell|hs)$/.test(lang);
    const isJson   = /^(json|jsonc)$/.test(lang);
    const isXml    = /^(html|htm|xml|svg)$/.test(lang);
    const src = String(code);
    const n = src.length;
    let out = '', i = 0;

    while (i < n) {
      const ch = src[i];
      const nx = i + 1 < n ? src[i + 1] : '';

      // Comments
      if (!isJson && ch === '/' && nx === '/') {
        const e = src.indexOf('\n', i);
        const end = e < 0 ? n : e;
        out += '<span class="tk-cm">' + escHtml(src.slice(i, end)) + '</span>';
        i = end; continue;
      }
      if (!isJson && ch === '/' && nx === '*') {
        const e = src.indexOf('*/', i + 2);
        const end = e < 0 ? n : e + 2;
        out += '<span class="tk-cm">' + escHtml(src.slice(i, end)) + '</span>';
        i = end; continue;
      }
      if (isHashCm && ch === '#') {
        const e = src.indexOf('\n', i);
        const end = e < 0 ? n : e;
        out += '<span class="tk-cm">' + escHtml(src.slice(i, end)) + '</span>';
        i = end; continue;
      }
      if (isDashCm && ch === '-' && nx === '-') {
        const e = src.indexOf('\n', i);
        const end = e < 0 ? n : e;
        out += '<span class="tk-cm">' + escHtml(src.slice(i, end)) + '</span>';
        i = end; continue;
      }
      if (isXml && ch === '<' && src.startsWith('<!--', i)) {
        const e = src.indexOf('-->', i + 4);
        const end = e < 0 ? n : e + 3;
        out += '<span class="tk-cm">' + escHtml(src.slice(i, end)) + '</span>';
        i = end; continue;
      }

      // Preprocessor / decorator
      if (!isHashCm && !isJson && ch === '#' && (i === 0 || src[i - 1] === '\n' || src[i - 1] === ' ' || src[i - 1] === '\t')) {
        let j = i + 1;
        while (j < n && /[a-zA-Z0-9_]/.test(src[j])) j++;
        if (j > i + 1) {
          out += '<span class="tk-pp">' + escHtml(src.slice(i, j)) + '</span>';
          i = j; continue;
        }
      }

      // Strings
      if (ch === '"' || ch === "'" || ch === '`') {
        const q = ch;
        let j = i + 1;
        while (j < n) {
          if (src[j] === '\\' && j + 1 < n) { j += 2; continue; }
          if (src[j] === q) { j++; break; }
          if (q !== '`' && src[j] === '\n' && !(lang === 'python' || lang === 'py')) break;
          j++;
        }
        const tok = src.slice(i, j);
        let cls = 'tk-st';
        if (isJson && q === '"') {
          let k = j; while (k < n && (src[k] === ' ' || src[k] === '\t')) k++;
          if (src[k] === ':') cls = 'tk-fn';
        }
        out += '<span class="' + cls + '">' + escHtml(tok) + '</span>';
        i = j; continue;
      }

      // Numbers
      if (/[0-9]/.test(ch) && (i === 0 || !/[a-zA-Z0-9_]/.test(src[i - 1]))) {
        let j = i;
        if (ch === '0' && (nx === 'x' || nx === 'X' || nx === 'b' || nx === 'B')) {
          j += 2; while (j < n && /[0-9a-fA-F_uUlL]/.test(src[j])) j++;
        } else {
          while (j < n && /[0-9._eE+\-fFuUlL]/.test(src[j])) {
            if ((src[j] === '+' || src[j] === '-') && src[j - 1] !== 'e' && src[j - 1] !== 'E') break;
            j++;
          }
        }
        out += '<span class="tk-num">' + escHtml(src.slice(i, j)) + '</span>';
        i = j; continue;
      }

      // Identifiers
      if (/[a-zA-Z_]/.test(ch)) {
        let j = i + 1;
        while (j < n && /[a-zA-Z0-9_]/.test(src[j])) j++;
        const word = src.slice(i, j);
        if (KW_COMMON.has(word) || KW_COMMON.has(word.toUpperCase() === word && lang === 'sql' ? word : '')) {
          out += '<span class="tk-kw">' + escHtml(word) + '</span>';
        } else if (TP_COMMON.has(word) || /^(Vk|GL_|OROCHI_)[A-Za-z0-9_]*$/.test(word)) {
          out += '<span class="tk-tp">' + escHtml(word) + '</span>';
        } else if (j < n && src[j] === '(') {
          out += '<span class="tk-fn">' + escHtml(word) + '</span>';
        } else {
          out += escHtml(word);
        }
        i = j; continue;
      }

      // XML/HTML tags
      if (isXml && ch === '<') {
        let j = i + 1;
        if (j < n && src[j] === '/') j++;
        while (j < n && /[a-zA-Z0-9_\-:]/.test(src[j])) j++;
        if (j > i + 1) {
          out += '<span class="tk-kw">' + escHtml(src.slice(i, j)) + '</span>';
          i = j; continue;
        }
      }

      out += escHtml(ch);
      i++;
    }
    return out;
  }

  function safeUrl(raw) {
    const u = String(raw || '').replace(/[\u0000-\u001f\u007f]/g, '').trim();
    if (/^(https?:\/\/|mailto:)/i.test(u)) return u;
    return '';
  }

  function renderInline(rawText) {
    // Split inline code spans first so contents are strictly literal and escaped
    const s = String(rawText || '');
    let out = '', i = 0;
    while (i < s.length) {
      const tick = s.indexOf('`', i);
      if (tick < 0) { out += renderInlineNonCode(s.slice(i)); break; }
      out += renderInlineNonCode(s.slice(i, tick));
      const end = s.indexOf('`', tick + 1);
      if (end < 0) { out += escHtml(s.slice(tick)); break; }
      out += '<code class="ic">' + escHtml(s.slice(tick + 1, end)) + '</code>';
      i = end + 1;
    }
    return out;
  }

  function formatEmphasis(e) {
    // Runs strictly over escaped non-link text (never mutates generated <a href="..."> tags)
    let o = e.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    o = o.replace(/__([^_]+)__/g, '<strong>$1</strong>');
    o = o.replace(/~~([^~]+)~~/g, '<del>$1</del>');
    o = o.replace(/(^|[^*\w])\*([^*\n]+)\*(?!\w)/g, '$1<em>$2</em>');
    return o;
  }

  function renderInlineNonCode(seg) {
    // Escape ALL characters first — zero raw HTML can ever survive!
    const e = escHtml(seg);
    const linkRe = /\[([^\]]+)\]\(([^)\s]+)\)/g;
    let out = '', last = 0, m;
    while ((m = linkRe.exec(e)) !== null) {
      out += formatEmphasis(e.slice(last, m.index));
      const lbl = formatEmphasis(m[1]);
      const urlEsc = m[2];
      const urlRaw = urlEsc.replace(/&amp;/g, '&').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&lt;/g, '<').replace(/&gt;/g, '>');
      const ok = safeUrl(urlRaw);
      out += ok
        ? ('<a href="' + escHtml(ok) + '" target="_blank" rel="noopener noreferrer nofollow">' + lbl + '</a>')
        : (lbl + ' (' + urlEsc + ')');
      last = linkRe.lastIndex;
    }
    out += formatEmphasis(e.slice(last));
    return out;
  }

  function splitTableRow(line) {
    let t = line.trim();
    if (t.startsWith('|')) t = t.slice(1);
    if (t.endsWith('|')) t = t.slice(0, -1);
    return t.split('|').map(c => c.trim());
  }

  function renderMarkdownBlocks(mdText) {
    const lines = String(mdText || '').split('\n');
    let html = '', i = 0;

    while (i < lines.length) {
      const ln = lines[i];
      if (!ln.trim()) { i++; continue; }

      // Heading
      const hm = /^(#{1,6})\s+(.*)$/.exec(ln);
      if (hm) {
        const lvl = hm[1].length;
        html += '<h' + lvl + '>' + renderInline(hm[2]) + '</h' + lvl + '>';
        i++; continue;
      }
      // HR
      if (/^\s*([-*_])\s*\1\s*\1[\s\-*_]*$/.test(ln)) {
        html += '<hr>'; i++; continue;
      }
      // Blockquote
      if (/^\s*>\s?/.test(ln)) {
        const bq = [];
        while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
          bq.push(lines[i].replace(/^\s*>\s?/, ''));
          i++;
        }
        html += '<blockquote>' + renderMarkdownBlocks(bq.join('\n')) + '</blockquote>';
        continue;
      }
      // GFM Table
      if (ln.indexOf('|') >= 0 && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(lines[i + 1])) {
        const hdr = splitTableRow(ln);
        i += 2;
        html += '<div class="tbl-wrap"><table><thead><tr>' + hdr.map(c => '<th>' + renderInline(c) + '</th>').join('') + '</tr></thead><tbody>';
        while (i < lines.length && lines[i].trim() && lines[i].indexOf('|') >= 0) {
          const row = splitTableRow(lines[i]);
          html += '<tr>' + hdr.map((_, ci) => '<td>' + renderInline(row[ci] || '') + '</td>').join('') + '</tr>';
          i++;
        }
        html += '</tbody></table></div>';
        continue;
      }
      // Unordered list
      if (/^\s*[-*+]\s+/.test(ln)) {
        html += '<ul>';
        while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
          html += '<li>' + renderInline(lines[i].replace(/^\s*[-*+]\s+/, '')) + '</li>';
          i++;
        }
        html += '</ul>'; continue;
      }
      // Ordered list
      if (/^\s*\d+[.)]\s+/.test(ln)) {
        html += '<ol>';
        while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) {
          html += '<li>' + renderInline(lines[i].replace(/^\s*\d+[.)]\s+/, '')) + '</li>';
          i++;
        }
        html += '</ol>'; continue;
      }
      // Paragraph
      const pLines = [];
      while (i < lines.length && lines[i].trim() &&
             !/^(#{1,6})\s+/.test(lines[i]) &&
             !/^\s*>\s?/.test(lines[i]) &&
             !/^\s*[-*+]\s+/.test(lines[i]) &&
             !/^\s*\d+[.)]\s+/.test(lines[i]) &&
             !/^\s*([-*_])\s*\1\s*\1[\s\-*_]*$/.test(lines[i])) {
        if (lines[i].indexOf('|') >= 0 && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(lines[i + 1])) break;
        pLines.push(lines[i]);
        i++;
      }
      html += '<p>' + pLines.map(renderInline).join('<br>') + '</p>';
    }
    return html;
  }

  function renderMarkdown(rawInput) {
    const src = String(rawInput || '').replace(/\r\n/g, '\n');
    const lines = src.split('\n');
    let out = '', textBuf = [], inCode = false, codeLang = '', codeLines = [];

    const flushText = () => {
      if (textBuf.length) {
        out += renderMarkdownBlocks(textBuf.join('\n'));
        textBuf = [];
      }
    };
    const flushCode = (closed) => {
      const lang = codeLang.replace(/[^a-zA-Z0-9_+#.\-]/g, '').slice(0, 20) || 'text';
      const rawCode = codeLines.join('\n');
      const hi = highlightCode(rawCode, lang);
      out += '<div class="code-wrap"><div class="code-head"><span class="code-lang">' + escHtml(lang) + (closed ? '' : ' · streaming') +
             '</span><button type="button" class="code-copy">Copy</button></div><pre class="code-pre"><code>' + hi + '</code></pre></div>';
      codeLines = []; codeLang = '';
    };

    for (let i = 0; i < lines.length; ++i) {
      const ln = lines[i];
      if (!inCode) {
        const fm = /^```([^\s`]*)\s*$/.exec(ln.trim());
        if (fm) {
          flushText();
          inCode = true;
          codeLang = fm[1] || '';
          codeLines = [];
        } else {
          textBuf.push(ln);
        }
      } else {
        if (/^```\s*$/.test(ln.trim())) {
          flushCode(true);
          inCode = false;
        } else {
          codeLines.push(ln);
        }
      }
    }
    if (inCode) flushCode(false);
    flushText();
    return out;
  }

  /* =====================================================================
   * Chat & Persistence Management
   * ===================================================================== */
  function getActiveChat() {
    let c = state.chats.find(x => x.id === state.activeId);
    if (!c) {
      c = { id: uid(), title: 'New Chat', ts: Date.now(), sys: state.cfg.sys || '', messages: [] };
      state.chats.unshift(c);
      state.activeId = c.id;
      saveChats();
    }
    return c;
  }

  function saveChats() {
    lsSet(LS_CHATS, state.chats.slice(0, 50));
    lsSet(LS_ACTIVE, state.activeId);
  }
  function saveCfg() { lsSet(LS_CFG, state.cfg); }

  function loadState() {
    const savedCfg = lsGet(LS_CFG, null);
    if (savedCfg && typeof savedCfg === 'object') {
      if (RS_MAP[savedCfg.rs]) state.cfg.rs = savedCfg.rs;
      if (typeof savedCfg.temp === 'number') state.cfg.temp = Math.max(0, Math.min(2, savedCfg.temp));
      if (typeof savedCfg.top_p === 'number') state.cfg.top_p = Math.max(0.1, Math.min(1, savedCfg.top_p));
      if (typeof savedCfg.max_tokens === 'number') state.cfg.max_tokens = Math.max(256, Math.min(32768, savedCfg.max_tokens));
      if (typeof savedCfg.preset === 'string') state.cfg.preset = savedCfg.preset;
      if (typeof savedCfg.sys === 'string') state.cfg.sys = savedCfg.sys;
      if (typeof savedCfg.dory_loops === 'number') state.cfg.dory_loops = Math.max(1, Math.min(4, Math.round(savedCfg.dory_loops)));
      if (typeof savedCfg.dory_think === 'boolean') state.cfg.dory_think = savedCfg.dory_think;
      if (typeof savedCfg.dory_think_budget === 'number') state.cfg.dory_think_budget = Math.max(0, Math.min(16384, Math.round(savedCfg.dory_think_budget)));
      if (typeof savedCfg.dory_loop_exit === 'boolean') state.cfg.dory_loop_exit = savedCfg.dory_loop_exit;
    }
    const savedChats = lsGet(LS_CHATS, []);
    if (Array.isArray(savedChats)) state.chats = savedChats.filter(c => c && c.id && Array.isArray(c.messages));
    state.activeId = lsGet(LS_ACTIVE, '') || (state.chats[0] ? state.chats[0].id : '');
    getActiveChat();
  }

  function isDory2Model() {
    return !!state.health.is_dory2 || String(state.health.arch || '').indexOf('dory2') === 0;
  }

  function syncControlsUI() {
    const isD2 = isDory2Model();
    const dBar = $('doryBar'), dGrp = $('doryGrp'), rsGrp = $('rsGrp');
    if (dBar) dBar.classList.toggle('show', isD2);
    if (dGrp) dGrp.style.display = isD2 ? 'flex' : 'none';
    if (rsGrp) rsGrp.style.display = isD2 ? 'none' : 'flex';
    if (isD2) {
      const k = Math.max(1, Math.min(state.health.dory_max_loops || 4, state.cfg.dory_loops || 2));
      const dLbl = 'K=' + k + ' · ' + (state.cfg.dory_think ? ('THINK ' + (state.cfg.dory_think_budget || '∞')) : 'FAST');
      ctlSummary.textContent = dLbl;
      if ($('doryVal')) $('doryVal').textContent = dLbl;
      document.querySelectorAll('#doryBar [data-dk], #doryKSeg [data-dk]').forEach(b => b.classList.toggle('on', Number(b.dataset.dk) === k));
      if ($('doryThinkPill')) $('doryThinkPill').classList.toggle('on', !!state.cfg.dory_think);
      if ($('doryThinkChk')) $('doryThinkChk').checked = !!state.cfg.dory_think;
      if ($('doryLoopExitChk')) $('doryLoopExitChk').checked = !!state.cfg.dory_loop_exit;
      if ($('doryTbVal')) $('doryTbVal').textContent = state.cfg.dory_think_budget > 0 ? String(state.cfg.dory_think_budget) : '∞';
      const tbs = $('doryTbSel');
      if (tbs && [...tbs.options].some(o => Number(o.value) === state.cfg.dory_think_budget)) tbs.value = String(state.cfg.dory_think_budget);
    } else {
      const rsInfo = RS_MAP[state.cfg.rs] || RS_MAP.high;
      ctlSummary.textContent = rsInfo.label;
      $('rsVal').textContent = rsInfo.label;
      document.querySelectorAll('#rsSeg button').forEach(b => b.classList.toggle('on', b.dataset.rs === state.cfg.rs));
      $('rsNote').textContent = state.health.supports_muse_rs
        ? 'Muse active: sends think=' + rsInfo.think + ' and "Reasoning strength: ' + rsInfo.level + '."'
        : 'Non-Muse template: sends think=' + rsInfo.think + ' (reasoning_strength=' + rsInfo.level + ').';
    }

    $('tempRng').value = String(state.cfg.temp);
    $('tempVal').textContent = state.cfg.temp.toFixed(2);
    $('topPRng').value = String(state.cfg.top_p);
    $('topPVal').textContent = state.cfg.top_p.toFixed(2);
    $('maxTokVal').textContent = String(state.cfg.max_tokens);
    const sel = $('maxTokSel');
    if ([...sel.options].some(o => Number(o.value) === state.cfg.max_tokens)) sel.value = String(state.cfg.max_tokens);
    document.querySelectorAll('#presetRow button').forEach(b => b.classList.toggle('on', b.dataset.preset === state.cfg.preset));
    $('sysPrompt').value = state.cfg.sys || '';
  }

  function renderChatList() {
    chatListEl.innerHTML = '';
    chatCountEl.textContent = String(state.chats.length);
    for (const c of state.chats) {
      const row = document.createElement('div');
      row.className = 'chat-item' + (c.id === state.activeId ? ' active' : '');
      row.dataset.cid = c.id;
      const meta = document.createElement('div'); meta.className = 'chat-meta';
      const title = document.createElement('div'); title.className = 'chat-title'; title.textContent = c.title || 'New Chat';
      const sub = document.createElement('div'); sub.className = 'chat-sub';
      sub.textContent = c.messages.length + ' msg · ' + fmtTime(c.ts || Date.now());
      meta.appendChild(title); meta.appendChild(sub);

      const acts = document.createElement('div'); acts.className = 'chat-acts';
      const ren = document.createElement('button'); ren.type = 'button'; ren.className = 'mini-act'; ren.textContent = '✎'; ren.title = 'Rename';
      ren.onclick = e => {
        e.stopPropagation();
        const nv = prompt('Rename chat:', c.title || 'New Chat');
        if (nv !== null && nv.trim()) { c.title = nv.trim().slice(0, 64); saveChats(); renderChatList(); }
      };
      const del = document.createElement('button'); del.type = 'button'; del.className = 'mini-act del'; del.textContent = '✕'; del.title = 'Delete chat';
      del.onclick = e => {
        e.stopPropagation();
        if (state.activeJob && c.id === state.activeId) stopJob();
        state.chats = state.chats.filter(x => x.id !== c.id);
        if (state.activeId === c.id) state.activeId = state.chats[0] ? state.chats[0].id : '';
        getActiveChat(); saveChats(); renderChatList(); renderMessages(true);
      };
      acts.appendChild(ren); acts.appendChild(del);
      row.appendChild(meta); row.appendChild(acts);
      row.onclick = () => {
        if (state.activeJob) stopJob();
        state.activeId = c.id; state.editingMsgId = ''; saveChats();
        renderChatList(); renderMessages(true); closeMobileOverlays();
      };
      chatListEl.appendChild(row);
    }
  }

  function updateHudFromHealth(h) {
    if (!h) return;
    state.health = Object.assign({}, state.health, h);
    mname.textContent = h.model || 'BLACKADDER';
    mquant.textContent = h.quant || '';
    mcache.style.display = h.warm_cache ? 'inline-flex' : 'none';
    mcache.textContent = h.warm_cache ? (isDory2Model() ? 'WARM D2' : 'WARM') : 'COLD';
    const shortM = String(h.model || 'BLACKADDER').split('/').pop().replace(/\.gguf$/i, '');
    inp.placeholder = window.innerWidth <= 600
      ? 'Message BLACKADDER...'
      : ('Ask ' + (shortM.length > 36 ? shortM.slice(0, 35) + '…' : shortM) + '...');
    gpuLbl.textContent = h.gpu_name ? h.gpu_name : '';

    if (typeof h.vram_gib === 'number') sVram.textContent = h.vram_gib.toFixed(2) + ' GiB';
    if (typeof h.vram_total_gib === 'number' && h.vram_total_gib > 0) {
      sVramTot.textContent = '/ ' + h.vram_total_gib.toFixed(1) + ' GiB';
      const pct = Math.max(0, Math.min(100, (100 * (h.vram_gib || 0)) / h.vram_total_gib));
      vramBar.style.width = pct.toFixed(1) + '%';
    }
    sCtx.textContent = fmtCtx(h.max_ctx);
    sKv.textContent = fmtKvMode(h.kv_mode);
    updateSpecHud(h.spec_enabled, h.spec_mode, h.spec_acc, h.spec_draft, h.spec_pct);
    state.visionEnabled = !!h.vision; /* [v2.0-vision] */
    const vh = $('visHint'); if (vh) vh.style.display = state.visionEnabled ? 'inline' : 'none';
    if (fileIn) fileIn.accept = state.visionEnabled ? 'image/*,*/*' : '';
    /* [v2.2-lora-api] Active LoRA badges & Image Studio status */
    const activeLoras = Array.isArray(h.loras) ? h.loras : [];
    if (mlora) {
      mlora.style.display = activeLoras.length ? 'inline-flex' : 'none';
      mlora.textContent = activeLoras.length + ' LoRA';
    }
    if (loraActiveNote) {
      loraActiveNote.textContent = activeLoras.length
        ? ('Active LLM LoRAs: ' + activeLoras.map(x => String(x.name || '') + ':' + Number(x.scale != null ? x.scale : 1).toFixed(2)).join(', '))
        : 'Active LLM LoRAs: none';
    }
    if (!state.loraSelTouched && activeLoras.length) {
      for (const al of activeLoras) {
        if (al && al.name) {
          const sc = Number.isFinite(Number(al.scale)) ? Math.max(0, Math.min(2, Number(al.scale))) : 1.0;
          state.loraSel.set(String(al.name), { enabled: true, scale: sc });
        }
      }
      renderLoras();
    } else if (applyLorasBtn) {
      updateLoraActionButtons();
    }
    if (imgArchBadge) {
      const en = !!h.image_gen_enabled;
      imgArchBadge.textContent = en ? String(h.image_arch || 'READY').toUpperCase() : 'OFF';
      imgArchBadge.className = 'badge ' + (en ? 'warm' : 'mut');
      if (imgGenBtn) imgGenBtn.disabled = !en || state.imgGenRunning || state.switching;
    }
    syncControlsUI();
  }

  function updateSpecHud(en, mode, acc, draft, pct) {
    if (!en || mode === 'off') {
      sSpec.textContent = 'OFF'; sSpec.className = 'v dim'; sSpecS.textContent = 'inactive'; return;
    }
    if (draft > 0 && typeof pct === 'number') {
      sSpec.textContent = pct.toFixed(1) + '%'; sSpec.className = 'v acc';
      sSpecS.textContent = mode + ' ' + acc + '/' + draft;
    } else {
      sSpec.textContent = mode === 'ngram_standby' ? 'WAIT' : 'ON';
      sSpec.className = 'v blue';
      sSpecS.textContent = mode === 'ngram' ? 'temp=0 ready' : mode;
    }
  }

  function buildMessageElement(msg, isLive) {
    const el = document.createElement('div');
    el.className = 'msg ' + (msg.role === 'user' ? 'user' : 'assistant');
    el.dataset.mid = msg.id;

    const head = document.createElement('div'); head.className = 'msg-head';
    const role = document.createElement('div'); role.className = 'msg-role';
    const rTxt = document.createElement('span'); rTxt.textContent = msg.role === 'user' ? 'Operator' : 'BLACKADDER';
    const rTime = document.createElement('span'); rTime.className = 'msg-time'; rTime.textContent = fmtTime(msg.ts || Date.now());
    role.appendChild(rTxt); role.appendChild(rTime);

    const tools = document.createElement('div'); tools.className = 'msg-tools';

    if (msg.role === 'user') {
      const editB = document.createElement('button'); editB.type = 'button'; editB.className = 'tbtn'; editB.textContent = 'Edit';
      editB.onclick = () => { state.editingMsgId = msg.id; renderMessages(false); };
      const cpB = document.createElement('button'); cpB.type = 'button'; cpB.className = 'tbtn'; cpB.textContent = 'Copy';
      cpB.onclick = () => copyText(msg.content || '', cpB, 'Copy');
      const delB = document.createElement('button'); delB.type = 'button'; delB.className = 'tbtn danger'; delB.textContent = 'Del';
      delB.onclick = () => deleteMessage(msg.id);
      tools.appendChild(editB); tools.appendChild(cpB); tools.appendChild(delB);
      head.appendChild(role); head.appendChild(tools);
      el.appendChild(head);

      if (state.editingMsgId === msg.id) {
        const eb = document.createElement('div'); eb.className = 'edit-box';
        const ta = document.createElement('textarea'); ta.value = msg.content || '';
        const ea = document.createElement('div'); ea.className = 'edit-acts';
        const cancel = document.createElement('button'); cancel.type = 'button'; cancel.className = 'tbtn'; cancel.textContent = 'Cancel';
        cancel.onclick = () => { state.editingMsgId = ''; renderMessages(false); };
        const saveOnly = document.createElement('button'); saveOnly.type = 'button'; saveOnly.className = 'tbtn'; saveOnly.textContent = 'Save';
        saveOnly.onclick = () => {
          msg.content = ta.value; state.editingMsgId = ''; saveChats(); renderMessages(false);
        };
        const saveRegen = document.createElement('button'); saveRegen.type = 'button'; saveRegen.className = 'tbtn ok'; saveRegen.textContent = 'Save & Regen';
        saveRegen.onclick = () => {
          const nv = ta.value.trim(); if (!nv) return;
          const chat = getActiveChat();
          const idx = chat.messages.findIndex(x => x.id === msg.id);
          if (idx >= 0) {
            chat.messages[idx].content = nv;
            chat.messages = chat.messages.slice(0, idx + 1);
            state.editingMsgId = ''; saveChats(); renderChatList(); renderMessages(true);
            startGeneration(chat);
          }
        };
        ea.appendChild(cancel); ea.appendChild(saveOnly); ea.appendChild(saveRegen);
        eb.appendChild(ta); eb.appendChild(ea); el.appendChild(eb);
      } else {
        const ut = document.createElement('div'); ut.className = 'user-text'; ut.textContent = msg.content || '';
        el.appendChild(ut);
      }
      return el;
    }

    // Assistant message
    const parsed = parseChannels(msg.raw || msg.content || '', { live: isLive, thinkStarted: !!msg.thinkStarted });
    const allThinkTxt = parsed.drawers.map(d => '[' + d.label + ']\n' + d.text).join('\n\n');

    if (parsed.drawers.length) {
      const cpT = document.createElement('button'); cpT.type = 'button'; cpT.className = 'tbtn'; cpT.textContent = 'Copy Think';
      cpT.onclick = () => copyText(allThinkTxt, cpT, 'Copy Think');
      tools.appendChild(cpT);
    }
    const cpA = document.createElement('button'); cpA.type = 'button'; cpA.className = 'tbtn'; cpA.textContent = 'Copy';
    cpA.onclick = () => copyText(parsed.answer || msg.content || msg.raw || '', cpA, 'Copy');
    const rgB = document.createElement('button'); rgB.type = 'button'; rgB.className = 'tbtn'; rgB.textContent = 'Regen';
    rgB.disabled = !!state.activeJob || state.switching;
    rgB.onclick = () => regenFromMessage(msg.id);
    const delB = document.createElement('button'); delB.type = 'button'; delB.className = 'tbtn danger'; delB.textContent = 'Del';
    delB.onclick = () => deleteMessage(msg.id);
    tools.appendChild(cpA); tools.appendChild(rgB); tools.appendChild(delB);
    head.appendChild(role); head.appendChild(tools);
    el.appendChild(head);

    if (parsed.drawers.length) {
      const dw = document.createElement('div'); dw.className = 'drawers';
      parsed.drawers.forEach((d, idx) => {
        const key = msg.id + ':' + idx;
        const det = document.createElement('details');
        det.className = 'ch-box' + (d.kind === 'commentary' ? ' commentary' : '');
        det.open = !!state.drawerOpenState.get(key);
        det.addEventListener('toggle', () => state.drawerOpenState.set(key, det.open));
        const sum = document.createElement('summary');
        const lf = document.createElement('span'); lf.className = 'ch-left';
        const chev = document.createElement('span'); chev.className = 'ch-chev'; chev.textContent = '▶';
        const lt = document.createElement('span'); lt.textContent = d.live ? (d.label + '...') : d.label;
        lf.appendChild(chev); lf.appendChild(lt);
        const st = document.createElement('span'); st.className = 'ch-stats';
        st.textContent = fmtNum(d.text.length) + ' chars · ~' + fmtNum(approxTok(d.text)) + ' tok';
        sum.appendChild(lf); sum.appendChild(st);
        const body = document.createElement('div'); body.className = 'ch-body'; body.textContent = d.text;
        det.appendChild(sum); det.appendChild(body);
        dw.appendChild(det);
      });
      el.appendChild(dw);
    }

    const ans = document.createElement('div'); ans.className = 'md';
    if (parsed.answer) {
      ans.innerHTML = renderMarkdown(parsed.answer);
      if (isLive && !parsed.inThink) {
        const cur = document.createElement('span'); cur.className = 'cursor'; ans.appendChild(cur);
      }
    } else if (isLive) {
      const waitMsg = document.createElement('span');
      waitMsg.style.cssText = 'font-family:var(--mono);font-size:12px;color:var(--dim)';
      waitMsg.textContent = msg.phase === 'prefill'
        ? ('Prefilling ' + (msg.pf_done || 0) + ' / ' + (msg.pf_total || 0) + ' tokens...')
        : (parsed.inThink ? 'Reasoning in progress (tap drawer above to inspect)...' : 'Starting on GPU...');
      ans.appendChild(waitMsg);
    }
    el.appendChild(ans);

    const foot = document.createElement('div'); foot.className = 'mfoot';
    const ftxt = document.createElement('span');
    if (msg.error) {
      ftxt.className = 'err'; ftxt.textContent = 'ERR: ' + msg.error;
    } else if (msg.statsText) {
      if (isLive) ftxt.className = 'live';
      ftxt.textContent = msg.statsText;
    } else {
      ftxt.textContent = isLive ? 'LIVE · Initializing...' : '';
    }
    foot.appendChild(ftxt);
    el.appendChild(foot);
    return el;
  }

  function renderHero() {
    const hero = document.createElement('div'); hero.className = 'hero';
    hero.innerHTML = '<div class="hero-badge"><svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#4ef2b0" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2L3 7v10l9 5 9-5V7z"/><path d="M8 12l4-4 4 4-4 4z"/></svg></div>' +
      '<h1>BLACKADDER v2.8.0</h1>' +
      '<p>Tactical pure Vulkan 1.2 inference desk — Dory2 dynamic K=1..4 loop steering, zero-drift warm disk cache, hot model &amp; multi-LoRA switching, native tool calling, and XSS-safe Markdown.</p>';
    const chips = document.createElement('div'); chips.className = 'hero-chips';
    const starters = [
      ['Security Audit', 'Audit a C++ integer overflow / bounds check pattern and give a minimal remediation diff.'],
      ['Vulkan 1.2', 'Explain VK_EXT_subgroup_size_control Wave32 forcing on AMD RDNA2 / Mesa RADV in 5 crisp bullets.'],
      ['Systems C++', 'Write a lock-free single-producer single-consumer RingBuffer<T> in C++17 with acquire/release ordering.'],
      ['Code Review', 'Compare prefix KV caching vs DeltaNet state snapshotting for multi-turn hybrid models.']
    ];
    for (const [k, q] of starters) {
      const b = document.createElement('button'); b.type = 'button'; b.className = 'chip';
      const s = document.createElement('span'); s.textContent = k;
      b.appendChild(s); b.appendChild(document.createTextNode(q));
      b.onclick = () => { inp.value = q; autoGrow(); inp.focus(); };
      chips.appendChild(b);
    }
    hero.appendChild(chips);
    return hero;
  }

  function renderMessages(scrollBottom) {
    const nearBottom = scrollBottom || (chatEl.scrollHeight - chatEl.scrollTop - chatEl.clientHeight < 140);
    const chat = getActiveChat();
    chatEl.innerHTML = '';
    if (!chat.messages.length) {
      chatEl.appendChild(renderHero());
      return;
    }
    for (const m of chat.messages) {
      const isLive = !!state.activeJob && m.id === state.activeMsgId;
      chatEl.appendChild(buildMessageElement(m, isLive));
    }
    if (nearBottom) chatEl.scrollTop = chatEl.scrollHeight;
  }

  function patchActiveMessageEl(msg) {
    const oldEl = chatEl.querySelector('[data-mid="' + msg.id + '"]');
    if (!oldEl) { renderMessages(true); return; }
    const nearBottom = (chatEl.scrollHeight - chatEl.scrollTop - chatEl.clientHeight < 140);
    const newEl = buildMessageElement(msg, true);
    oldEl.replaceWith(newEl);
    if (nearBottom) chatEl.scrollTop = chatEl.scrollHeight;
  }

  function deleteMessage(mid) {
    const chat = getActiveChat();
    if (state.activeJob && mid === state.activeMsgId) stopJob();
    chat.messages = chat.messages.filter(m => m.id !== mid);
    saveChats(); renderChatList(); renderMessages(false);
  }

  function regenFromMessage(mid) {
    if (state.activeJob || state.switching) return;
    const chat = getActiveChat();
    const idx = chat.messages.findIndex(m => m.id === mid);
    if (idx < 0) return;
    chat.messages = chat.messages.slice(0, idx);
    saveChats(); renderMessages(true);
    startGeneration(chat);
  }

  function setRunning(on) {
    btn.style.display = on ? 'none' : 'inline-flex';
    btn.style.alignItems = 'center';
    stp.style.display = on ? 'inline-flex' : 'none';
    stp.style.alignItems = 'center';
    btn.disabled = state.switching;
  }

  function buildApiMessages(chat) {
    const out = [];
    const sys = (state.cfg.sys || '').trim();
    if (sys) out.push({ role: 'system', content: sys });
    for (const m of chat.messages) {
      if (m.role === 'user') out.push({ role: 'user', content: m.content || '' });
      else if (m.role === 'assistant') {
        const clean = m.content || parseChannels(m.raw || '', { live: false, thinkStarted: !!m.thinkStarted }).answer || m.raw || '';
        if (clean) out.push({ role: 'assistant', content: clean });
      }
    }
    return out;
  }

  async function startGeneration(chat) {
    if (state.activeJob || state.switching) return;
    const isD2 = isDory2Model();
    const rsInfo = RS_MAP[state.cfg.rs] || RS_MAP.high;
    const wantThink = isD2 ? !!state.cfg.dory_think : rsInfo.think;
    const apiMsgs = buildApiMessages(chat);
    if (!apiMsgs.length) return;

    const aMsg = {
      id: uid(), role: 'assistant', raw: '', content: '', ts: Date.now(),
      thinkStarted: wantThink, phase: 'prefill', pf_done: 0, pf_total: 0,
      statsText: 'Starting on GPU...', error: ''
    };
    chat.messages.push(aMsg);
    state.activeMsgId = aMsg.id;
    state.activeThinkStarted = wantThink;
    saveChats(); renderChatList(); renderMessages(true);
    setRunning(true); sSt.textContent = 'START'; sTok.textContent = '0 tok';

    try {
      const reqBody = {
        messages: apiMsgs,
        max_tokens: state.cfg.max_tokens,
        temperature: state.cfg.temp,
        top_p: state.cfg.top_p,
        think: wantThink,
        reasoning_strength: isD2 ? (wantThink ? 8 : 0) : rsInfo.level
      };
      if (isD2) {
        reqBody.dory_loops = state.cfg.dory_loops || 2;
        reqBody.think_budget = wantThink ? (state.cfg.dory_think_budget || 0) : 0;
        reqBody.think_loop_exit = !!state.cfg.dory_loop_exit;
        reqBody.repeat_penalty = 1.0;
      }
      if (state.lastImages && state.lastImages.length) reqBody.images = state.lastImages; /* [v2.0-vision] */
      const r = await apiFetch('/api/start', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(reqBody)
      });
      const d = await r.json();
      if (!r.ok || !d.job_id) throw new Error(d.error || ('HTTP ' + r.status));
      state.activeJob = d.job_id;
      lsSet(LS_JOB, { job_id: d.job_id, chat_id: chat.id, msg_id: aMsg.id, think: wantThink });
      pollOnce();
    } catch (err) {
      aMsg.error = String(err.message || err);
      aMsg.statsText = '';
      state.activeJob = 0; state.activeMsgId = '';
      saveChats(); setRunning(false); renderMessages(true);
      toast('Start failed: ' + aMsg.error, true);
    }
  }

  function applyPollToHud(j, aMsg) {
    if (typeof j.vram_gib === 'number' && j.vram_gib > 0) {
      sVram.textContent = j.vram_gib.toFixed(2) + ' GiB';
      if (j.vram_total_gib > 0) {
        sVramTot.textContent = '/ ' + j.vram_total_gib.toFixed(1) + ' GiB';
        vramBar.style.width = Math.max(0, Math.min(100, 100 * j.vram_gib / j.vram_total_gib)).toFixed(1) + '%';
      }
    }
    if (j.max_ctx > 0) sCtx.textContent = fmtCtx(j.max_ctx);
    if (j.kv_mode) sKv.textContent = fmtKvMode(j.kv_mode);
    updateSpecHud(j.spec_enabled, j.spec_mode, j.spec_acc, j.spec_draft, j.spec_pct);

    if (j.pf_tps > 0) {
      sPf.textContent = j.pf_tps.toFixed(0) + ' t/s';
      sPf.className = 'v blue';
      sPfMs.textContent = (j.pf_ms || 0).toFixed(0) + ' ms';
    }
    if (j.pf_cached > 0) {
      sCache.textContent = 'HIT ' + j.pf_cached + 't';
      sCache.className = 'v acc';
      cCache.classList.add('hit');
    } else if (j.pf_total > 0) {
      sCache.textContent = 'MISS';
      sCache.className = 'v amber';
      cCache.classList.remove('hit');
    }

    if (j.phase === 'prefill') {
      sSt.textContent = 'PF ' + j.pf_done + '/' + j.pf_total;
      sTps.textContent = j.pf_tps > 0 ? j.pf_tps.toFixed(0) + ' pf/s' : 'prefill';
      aMsg.phase = 'prefill'; aMsg.pf_done = j.pf_done; aMsg.pf_total = j.pf_total;
      aMsg.statsText = 'PREFILL: ' + j.pf_done + ' / ' + j.pf_total + ' tok' + (j.pf_cached > 0 ? (' · cache hit ' + j.pf_cached + 't') : '');
      return;
    }
    aMsg.phase = j.phase;
    aMsg.raw = j.text || '';
    if (typeof j.think_started === 'boolean') aMsg.thinkStarted = j.think_started;
    const done = (j.phase === 'done' || j.phase === 'stopped' || j.phase === 'error' || j.phase === 'idle');
    const parsed = parseChannels(aMsg.raw, { live: !done, thinkStarted: aMsg.thinkStarted });
    aMsg.content = parsed.answer || (done ? aMsg.raw : '');
    if (j.tps > 0) sTps.textContent = j.tps.toFixed(1) + ' t/s';
    sTok.textContent = (j.tok || 0) + ' tok';
    sSt.textContent = done ? j.phase.toUpperCase() : (parsed.inThink ? 'THINK' : 'STREAM');
    if (j.error) { aMsg.error = j.error; aMsg.statsText = ''; }
    else {
      const parts = [
        (done ? j.phase.toUpperCase() : 'LIVE'),
        (j.tps || 0).toFixed(1) + ' t/s',
        (j.tok || 0) + ' tok',
        (j.sec || 0).toFixed(1) + 's'
      ];
      if (j.dory_loops > 0) parts.push('K=' + j.dory_loops);
      if (j.think_forced) parts.push('think-capped');
      if (j.pf_cached > 0) parts.push('cache ' + j.pf_cached + 't');
      if (j.spec_draft > 0 && typeof j.spec_pct === 'number') parts.push('spec ' + j.spec_pct.toFixed(0) + '%');
      aMsg.statsText = parts.join(' · ');
    }
  }

  async function pollOnce() {
    if (!state.activeJob) return;
    try {
      const r = await apiFetch('/api/poll?id=' + state.activeJob, { cache: 'no-store' });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const j = await r.json();
      const chat = getActiveChat();
      const aMsg = chat.messages.find(m => m.id === state.activeMsgId);
      if (!aMsg) { state.activeJob = 0; setRunning(false); return; }
      applyPollToHud(j, aMsg);
      const done = (j.phase === 'done' || j.phase === 'stopped' || j.phase === 'error' || j.phase === 'idle');
      if (done) {
        state.activeJob = 0; state.activeMsgId = ''; lsDel(LS_JOB);
        if (state.pollTimer) { clearTimeout(state.pollTimer); state.pollTimer = null; }
        saveChats(); setRunning(false); renderMessages(false);
        return;
      }
      patchActiveMessageEl(aMsg);
    } catch (_) {
      // Transient Safari sleep / reconnect — keep polling cleanly
    }
    state.pollTimer = setTimeout(pollOnce, 100);
  }

  async function stopJob() {
    if (state.pollTimer) { clearTimeout(state.pollTimer); state.pollTimer = null; }
    await apiFetch('/api/stop', { method: 'POST' }).catch(() => {});
  }

  /* =====================================================================
   * Hot Model Switcher (GET /api/models + POST /api/switch)
   * ===================================================================== */
  async function loadModels() {
    try {
      const r = await apiFetch('/api/models', { cache: 'no-store' });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const d = await r.json();
      renderModels(d);
    } catch (err) {
      modelListEl.innerHTML = '';
      const msg = document.createElement('div'); msg.className = 'model-group';
      msg.textContent = 'Model scan failed: ' + (err.message || err);
      modelListEl.appendChild(msg);
    }
  }

  function renderModels(d) {
    modelListEl.innerHTML = '';
    const models = (d && Array.isArray(d.models)) ? d.models : [];
    if (!models.length) {
      const msg = document.createElement('div'); msg.className = 'model-group';
      msg.textContent = d && d.hot_switch === false ? 'Hot switch disabled' : 'No primary .gguf found';
      modelListEl.appendChild(msg);
      return;
    }
    let lastGroup = '';
    for (const m of models) {
      if (m.group && m.group !== lastGroup) {
        lastGroup = m.group;
        const g = document.createElement('div'); g.className = 'model-group'; g.textContent = lastGroup;
        modelListEl.appendChild(g);
      }
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'm-item' + (m.active ? ' active' : '');
      b.disabled = state.switching;

      const top = document.createElement('div'); top.className = 'm-top';
      const dot = document.createElement('span'); dot.className = 'm-dot';
      const nm = document.createElement('span'); nm.className = 'm-name'; nm.textContent = m.name; nm.title = m.id;
      top.appendChild(dot); top.appendChild(nm);

      const meta = document.createElement('div'); meta.className = 'm-meta';
      const sz = document.createElement('span'); sz.textContent = (m.size_gib || 0).toFixed(1) + ' GiB';
      meta.appendChild(sz);
      if (m.shard_count > 1) {
        const sh = document.createElement('span'); sh.className = 'badge info'; sh.textContent = m.shard_count + ' sh';
        meta.appendChild(sh);
      }
      const cb = document.createElement('span');
      cb.className = 'badge ' + (m.warm_cache ? 'warm' : 'cold');
      cb.textContent = m.warm_cache ? ('WARM ' + (m.cache_label || 'v10')) : 'COLD';
      meta.appendChild(cb);
      if (m.active) {
        const ac = document.createElement('span'); ac.className = 'badge mut'; ac.textContent = 'LIVE';
        meta.appendChild(ac);
      }
      b.appendChild(top); b.appendChild(meta);
      b.onclick = () => switchModel(m);
      modelListEl.appendChild(b);
    }
  }

  async function switchModel(m) {
    if (state.switching || m.active) return;
    if (state.activeJob) await stopJob();
    state.switching = true;
    const t0 = Date.now();
    switchBar.classList.add('show');
    switchTxt.textContent = 'Switching to ' + m.name + '... (0.0s)';
    sSt.textContent = 'SWITCH';
    btn.disabled = true;
    document.querySelectorAll('.m-item').forEach(el => { el.disabled = true; });
    if (state.switchTimer) clearInterval(state.switchTimer);
    state.switchTimer = setInterval(() => {
      switchTxt.textContent = 'Switching to ' + m.name + '... (' + ((Date.now() - t0) / 1000).toFixed(1) + 's)';
    }, 100);

    try {
      const r = await apiFetch('/api/switch', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id: m.id })
      });
      const d = await r.json();
      if (!r.ok || !d.ok) throw new Error(d.error || ('HTTP ' + r.status));
      if (d.health) updateHudFromHealth(d.health);
      sCache.textContent = 'IDLE'; sCache.className = 'v dim'; cCache.classList.remove('hit');
      sPf.textContent = '--'; sPf.className = 'v'; sPfMs.textContent = 'idle';
      sTps.textContent = 'ready'; sTok.textContent = '0 tok'; sSt.textContent = 'READY';
      toast('Switched to ' + m.name + ' in ' + (d.switch_sec || 0).toFixed(2) + 's');
    } catch (err) {
      toast('Switch failed: ' + (err.message || err), true);
      sSt.textContent = 'READY';
    } finally {
      if (state.switchTimer) { clearInterval(state.switchTimer); state.switchTimer = null; }
      state.switching = false;
      switchBar.classList.remove('show');
      btn.disabled = false;
      await fetchHealth();
      await loadModels();
      renderMessages(false);
    }
  }

  /* =====================================================================
   * [v2.2-lora-api] Universal LoRA Stack Picker & Image Studio (100% XSS-safe)
   * ===================================================================== */
  function getSelectedLorasPayload() {
    const out = [];
    for (const item of state.lorasCatalog) {
      const sel = state.loraSel.get(item.name);
      if (sel && sel.enabled) {
        const sc = Number.isFinite(sel.scale) ? Math.max(0, Math.min(2, sel.scale)) : 1.0;
        out.push({ name: item.name, scale: Number(sc.toFixed(2)) });
      }
    }
    return out;
  }

  function updateLoraActionButtons() {
    const selList = getSelectedLorasPayload();
    const activeCount = Array.isArray(state.health.loras) ? state.health.loras.length : 0;
    if (loraCntEl) loraCntEl.textContent = selList.length + ' selected';
    if (applyLorasBtn) {
      applyLorasBtn.disabled = state.switching || (!state.lorasConfigured && activeCount === 0);
      if (selList.length > 0) applyLorasBtn.textContent = 'Apply to LLM (' + selList.length + ')';
      else if (activeCount > 0) applyLorasBtn.textContent = 'Unload LLM LoRAs';
      else applyLorasBtn.textContent = 'Apply to LLM';
    }
    if (clearLorasBtn) clearLorasBtn.disabled = state.switching || selList.length === 0;
  }

  async function loadLoras() {
    if (!loraListEl) return;
    try {
      const r = await apiFetch('/v1/loras', { cache: 'no-store' });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const d = await r.json();
      state.lorasConfigured = !!(d && d.loras_dir_configured);
      state.lorasCatalog = (d && Array.isArray(d.data)) ? d.data : [];
      renderLoras();
    } catch (err) {
      loraListEl.innerHTML = '';
      const msg = document.createElement('div'); msg.className = 'seg-note';
      msg.textContent = 'LoRA scan failed: ' + (err.message || err);
      loraListEl.appendChild(msg);
      updateLoraActionButtons();
    }
  }

  function renderLoras() {
    if (!loraListEl) return;
    loraListEl.innerHTML = '';
    if (!state.lorasConfigured) {
      const note = document.createElement('div'); note.className = 'seg-note';
      note.textContent = 'Pass --loras-dir <dir> to discover & hot-swap LoRAs.';
      loraListEl.appendChild(note);
      updateLoraActionButtons();
      return;
    }
    if (!state.lorasCatalog.length) {
      const note = document.createElement('div'); note.className = 'seg-note';
      note.textContent = 'No .safetensors / .gguf LoRAs found in --loras-dir.';
      loraListEl.appendChild(note);
      updateLoraActionButtons();
      return;
    }
    for (const item of state.lorasCatalog) {
      const name = String(item.name || '');
      let sel = state.loraSel.get(name);
      if (!sel) {
        sel = { enabled: false, scale: 1.0 };
        state.loraSel.set(name, sel);
      }
      const card = document.createElement('div');
      card.className = 'lora-item' + (sel.enabled ? ' on' : '');

      const top = document.createElement('div'); top.className = 'lora-top';
      const cb = document.createElement('input'); cb.type = 'checkbox'; cb.checked = !!sel.enabled;
      const nm = document.createElement('span'); nm.className = 'lora-name'; nm.textContent = name; nm.title = name;
      top.appendChild(cb); top.appendChild(nm);

      const meta = document.createElement('div'); meta.className = 'lora-meta';
      const bArch = document.createElement('span'); bArch.className = 'badge info'; bArch.textContent = String(item.arch || 'unknown');
      const bAlgo = document.createElement('span'); bAlgo.className = 'badge mut'; bAlgo.textContent = String(item.algo || 'lora');
      meta.appendChild(bArch); meta.appendChild(bAlgo);
      if (Number(item.rank) > 0) {
        const bRank = document.createElement('span'); bRank.className = 'badge warm'; bRank.textContent = 'r' + String(item.rank);
        meta.appendChild(bRank);
      }
      if (Number(item.bytes) > 0) {
        const bSz = document.createElement('span'); bSz.textContent = fmtBytes(Number(item.bytes));
        meta.appendChild(bSz);
      }

      const slRow = document.createElement('div'); slRow.className = 'lora-sl-row';
      const rng = document.createElement('input');
      rng.type = 'range'; rng.min = '0'; rng.max = '2'; rng.step = '0.05';
      rng.value = Number(sel.scale).toFixed(2);
      rng.disabled = !sel.enabled;
      const scVal = document.createElement('span'); scVal.className = 'lora-sc-val';
      scVal.textContent = Number(sel.scale).toFixed(2);
      slRow.appendChild(rng); slRow.appendChild(scVal);

      cb.addEventListener('change', () => {
        state.loraSelTouched = true;
        sel.enabled = cb.checked;
        rng.disabled = !sel.enabled;
        card.classList.toggle('on', sel.enabled);
        updateLoraActionButtons();
      });
      rng.addEventListener('input', () => {
        state.loraSelTouched = true;
        sel.scale = Math.max(0, Math.min(2, Number(rng.value)));
        scVal.textContent = sel.scale.toFixed(2);
      });

      card.appendChild(top);
      card.appendChild(meta);
      card.appendChild(slRow);
      loraListEl.appendChild(card);
    }
    updateLoraActionButtons();
  }

  async function applyLorasToLlm() {
    if (state.switching) return;
    if (state.activeJob) await stopJob();
    const stack = getSelectedLorasPayload();
    state.switching = true;
    const t0 = Date.now();
    switchBar.classList.add('show');
    switchTxt.textContent = 'Reloading LLM with ' + stack.length + ' LoRA(s)... (0.0s)';
    sSt.textContent = 'LORA';
    btn.disabled = true;
    updateLoraActionButtons();
    if (state.switchTimer) clearInterval(state.switchTimer);
    state.switchTimer = setInterval(() => {
      switchTxt.textContent = 'Reloading LLM with ' + stack.length + ' LoRA(s)... (' + ((Date.now() - t0) / 1000).toFixed(1) + 's)';
    }, 100);
    try {
      const r = await apiFetch('/v1/models/load', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ loras: stack })
      });
      const d = await r.json();
      if (!r.ok || !d.ok) throw new Error(d.error || ('HTTP ' + r.status));
      if (d.health) updateHudFromHealth(d.health);
      sCache.textContent = 'IDLE'; sCache.className = 'v dim'; cCache.classList.remove('hit');
      sSt.textContent = 'READY';
      toast(d.already_active
        ? 'LoRA stack already active'
        : ('Applied ' + stack.length + ' LoRA(s) in ' + (d.switch_sec || 0).toFixed(2) + 's'));
    } catch (err) {
      toast('LoRA reload failed: ' + (err.message || err), true);
      sSt.textContent = 'READY';
    } finally {
      if (state.switchTimer) { clearInterval(state.switchTimer); state.switchTimer = null; }
      state.switching = false;
      switchBar.classList.remove('show');
      btn.disabled = false;
      await fetchHealth();
      await loadModels();
      updateLoraActionButtons();
    }
  }

  async function generateImageFromUI() {
    if (state.imgGenRunning || state.switching || !state.health.image_gen_enabled) return;
    const promptTxt = (imgPromptEl ? imgPromptEl.value.trim() : '');
    if (!promptTxt) { toast('Enter an image prompt first', true); return; }
    state.imgGenRunning = true;
    if (imgGenBtn) { imgGenBtn.disabled = true; imgGenBtn.textContent = 'Generating...'; }
    try {
      const payload = {
        prompt: promptTxt,
        size: imgSizeSel ? imgSizeSel.value : '1024x1024',
        seed: Number(imgSeedIn && imgSeedIn.value !== '' ? imgSeedIn.value : 42)
      };
      if (imgStepsIn && imgStepsIn.value.trim() !== '') {
        const st = Number(imgStepsIn.value);
        if (Number.isFinite(st) && st >= 1) payload.steps = Math.round(st);
      }
      const stack = getSelectedLorasPayload();
      if (state.lorasConfigured) payload.loras = stack;
      if (state.imgRefDataUrl && isSafeDataImageUri(state.imgRefDataUrl)) {
        payload.image = state.imgRefDataUrl;
        const strVal = Number(imgStrengthIn ? imgStrengthIn.value : 0.75);
        if (Number.isFinite(strVal)) payload.strength = Math.max(0.05, Math.min(1, strVal));
      }
      const r = await apiFetch('/v1/images/generations', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const d = await r.json();
      if (!r.ok || !d || !Array.isArray(d.data) || !d.data[0] || typeof d.data[0].b64_json !== 'string') {
        throw new Error((d && d.error && d.error.message) || (d && d.error) || ('HTTP ' + r.status));
      }
      const b64 = d.data[0].b64_json;
      if (!/^[A-Za-z0-9+/=\s]+$/.test(b64)) throw new Error('Invalid image payload');
      const dataUri = 'data:image/png;base64,' + b64;
      if (imgPreviewWrap) {
        imgPreviewWrap.innerHTML = '';
        const img = document.createElement('img');
        img.src = dataUri;
        img.alt = 'Generated image';
        const dl = document.createElement('a');
        dl.className = 'icon-btn';
        dl.href = dataUri;
        dl.download = 'blackadder-' + Date.now() + '.png';
        dl.textContent = 'Download PNG (' + String(d.arch || 'image') + ')';
        dl.style.textDecoration = 'none';
        imgPreviewWrap.appendChild(img);
        imgPreviewWrap.appendChild(dl);
        imgPreviewWrap.classList.add('show');
      }
      toast('Generated image (' + String(d.arch || 'ok') + ')');
    } catch (err) {
      toast('Image generation failed: ' + (err.message || err), true);
    } finally {
      state.imgGenRunning = false;
      if (imgGenBtn) {
        imgGenBtn.textContent = 'Generate Image';
        imgGenBtn.disabled = !state.health.image_gen_enabled || state.switching;
      }
    }
  }

  /* =====================================================================
   * File Attachments (Drag & Drop + Picker)
   * ===================================================================== */
  function isSafeDataImageUri(u) { /* [v2.0-vision] strict XSS-safe allowlist */
    return typeof u === 'string' && /^data:image\/(png|jpeg|jpg|webp|bmp|gif);base64,[A-Za-z0-9+/=\s]+$/.test(u);
  }

  function renderAttachments() {
    attRow.innerHTML = '';
    const hasAny = state.attachments.length > 0 || state.images.length > 0;
    attRow.classList.toggle('show', hasAny);
    state.images.forEach((im, idx) => {
      const ch = document.createElement('div'); ch.className = 'att-chip';
      if (isSafeDataImageUri(im.dataUrl)) {
        const img = document.createElement('img'); img.className = 'att-thumb'; img.src = im.dataUrl; img.alt = im.name || 'image';
        ch.appendChild(img);
      }
      const an = document.createElement('span'); an.className = 'an'; an.textContent = im.name || 'image';
      const as = document.createElement('span'); as.className = 'as'; as.textContent = fmtBytes(im.size || 0);
      const rm = document.createElement('button'); rm.type = 'button'; rm.textContent = '×';
      rm.onclick = () => { state.images.splice(idx, 1); renderAttachments(); };
      ch.appendChild(an); ch.appendChild(as); ch.appendChild(rm);
      attRow.appendChild(ch);
    });
    state.attachments.forEach((a, idx) => {
      const ch = document.createElement('div'); ch.className = 'att-chip';
      const an = document.createElement('span'); an.className = 'an'; an.textContent = a.name;
      const as = document.createElement('span'); as.className = 'as'; as.textContent = fmtBytes(a.size);
      const rm = document.createElement('button'); rm.type = 'button'; rm.textContent = '×';
      rm.onclick = () => { state.attachments.splice(idx, 1); renderAttachments(); };
      ch.appendChild(an); ch.appendChild(as); ch.appendChild(rm);
      attRow.appendChild(ch);
    });
  }

  function addFiles(fileList) {
    const files = Array.from(fileList || []);
    for (const f of files) {
      if (f.type && f.type.startsWith('image/')) { /* [v2.0-vision] */
        if (!state.visionEnabled) {
          toast('Vision disabled (start server with --mmproj)', true); continue;
        }
        if (f.size > 10 * 1024 * 1024) {
          toast('Skipped ' + f.name + ' (>10 MB image cap)', true); continue;
        }
        if (state.images.length >= 4) {
          toast('Max 4 images per turn', true); continue;
        }
        const rd = new FileReader();
        rd.onload = () => {
          const url = String(rd.result || '');
          if (!isSafeDataImageUri(url)) { toast('Unsupported image format: ' + f.name, true); return; }
          state.images.push({ name: f.name || 'image', size: f.size, dataUrl: url });
          renderAttachments();
        };
        rd.onerror = () => toast('Image read failed: ' + f.name, true);
        rd.readAsDataURL(f);
        continue;
      }
      if (f.size > MAX_ATT_BYTES) {
        toast('Skipped ' + f.name + ' (>512 KB cap)', true); continue;
      }
      const reader = new FileReader();
      reader.onload = () => {
        const txt = String(reader.result || '');
        if (txt.indexOf('\u0000') >= 0) {
          toast('Skipped binary file: ' + f.name, true); return;
        }
        state.attachments.push({ name: f.name, size: f.size, text: txt });
        renderAttachments();
      };
      reader.onerror = () => toast('Read failed: ' + f.name, true);
      reader.readAsText(f);
    }
  }

  function composeWithAttachments(userText) {
    if (!state.attachments.length) return userText;
    const blocks = state.attachments.map(a => {
      const ext = (a.name.split('.').pop() || '').replace(/[^a-zA-Z0-9_+-]/g, '').slice(0, 16);
      const fence = a.text.indexOf('```') >= 0 ? '````' : '```';
      return 'File: ' + a.name + '\n' + fence + ext + '\n' + a.text + (a.text.endsWith('\n') ? '' : '\n') + fence;
    });
    return blocks.join('\n\n') + (userText ? ('\n\n' + userText) : '');
  }

  /* =====================================================================
   * Export Markdown / JSON
   * ===================================================================== */
  function downloadBlob(name, mime, content) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a'); a.href = url; a.download = name;
    document.body.appendChild(a); a.click(); document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  function exportMarkdown() {
    const c = getActiveChat();
    const lines = ['# ' + (c.title || 'BLACKADDER Chat'), '', '_Exported from BLACKADDER v2.2 (' + (state.health.model || 'unknown') + ')_', ''];
    if (state.cfg.sys) lines.push('> System: ' + state.cfg.sys.replace(/\n/g, '\n> '), '');
    for (const m of c.messages) {
      if (m.role === 'user') lines.push('## Operator', '', m.content || '', '');
      else {
        const p = parseChannels(m.raw || m.content || '', { live: false, thinkStarted: !!m.thinkStarted });
        lines.push('## BLACKADDER', '');
        for (const d of p.drawers) lines.push('<details><summary>' + d.label + '</summary>', '', '```text', d.text, '```', '</details>', '');
        lines.push(p.answer || m.content || '', '');
      }
    }
    const slug = (c.title || 'chat').toLowerCase().replace(/[^a-z0-9]+/g, '-').slice(0, 40) || 'chat';
    downloadBlob('blackadder-' + slug + '.md', 'text/markdown;charset=utf-8', lines.join('\n'));
  }
  function exportJson() {
    const c = getActiveChat();
    const payload = { app: 'BLACKADDER v2.2', model: state.health.model || '', config: state.cfg, chat: c };
    const slug = (c.title || 'chat').toLowerCase().replace(/[^a-z0-9]+/g, '-').slice(0, 40) || 'chat';
    downloadBlob('blackadder-' + slug + '.json', 'application/json;charset=utf-8', JSON.stringify(payload, null, 2));
  }

  /* =====================================================================
   * Overlays, Events, Startup
   * ===================================================================== */
  function isMobile() { return window.innerWidth <= 960; }
  function closeMobileOverlays() {
    app.classList.remove('sb-mobile-open');
    app.classList.remove('dr-open');
    drawer.classList.remove('open');
    scrim.classList.remove('show');
  }
  $('sbToggle').onclick = () => {
    if (isMobile()) {
      const open = app.classList.toggle('sb-mobile-open');
      app.classList.remove('dr-open');
      drawer.classList.remove('open');
      scrim.classList.toggle('show', open);
    } else {
      app.classList.toggle('sb-collapsed');
    }
  };
  $('ctlToggle').onclick = () => {
    const open = drawer.classList.toggle('open');
    app.classList.toggle('dr-open', open);
    app.classList.remove('sb-mobile-open');
    scrim.classList.toggle('show', open);
  };
  $('drClose').onclick = closeMobileOverlays;
  scrim.onclick = closeMobileOverlays;

  // Delegated 1-tap Copy handler for syntax-highlighted code blocks (reads exact raw textContent!)
  chatEl.addEventListener('click', e => {
    const cp = e.target.closest('.code-copy');
    if (!cp) return;
    const wrap = cp.closest('.code-wrap');
    const code = wrap ? wrap.querySelector('code') : null;
    if (code) copyText(code.textContent || '', cp, 'Copy');
  });

  // Dory2 dynamic loop depth & think controls
  const setDoryK = k => {
    state.cfg.dory_loops = Math.max(1, Math.min(state.health.dory_max_loops || 4, Number(k) || 2));
    saveCfg(); syncControlsUI();
    toast('Dory2 loop depth -> K=' + state.cfg.dory_loops);
  };
  if ($('doryBar')) $('doryBar').addEventListener('click', e => {
    const b = e.target.closest('button[data-dk]');
    if (b) { setDoryK(b.dataset.dk); return; }
    if (e.target.closest('#doryThinkPill')) {
      state.cfg.dory_think = !state.cfg.dory_think; saveCfg(); syncControlsUI();
      toast('Dory2 <think> ' + (state.cfg.dory_think ? 'ON' : 'OFF'));
    }
  });
  if ($('doryKSeg')) $('doryKSeg').addEventListener('click', e => {
    const b = e.target.closest('button[data-dk]');
    if (b) setDoryK(b.dataset.dk);
  });
  if ($('doryThinkChk')) $('doryThinkChk').addEventListener('change', e => {
    state.cfg.dory_think = !!e.target.checked; saveCfg(); syncControlsUI();
  });
  if ($('doryTbSel')) $('doryTbSel').addEventListener('change', e => {
    state.cfg.dory_think_budget = Math.max(0, Number(e.target.value) || 0); saveCfg(); syncControlsUI();
  });
  if ($('doryLoopExitChk')) $('doryLoopExitChk').addEventListener('change', e => {
    state.cfg.dory_loop_exit = !!e.target.checked; saveCfg(); syncControlsUI();
  });

  // Reasoning strength selector
  $('rsSeg').addEventListener('click', e => {
    const b = e.target.closest('button[data-rs]');
    if (!b) return;
    state.cfg.rs = b.dataset.rs; saveCfg(); syncControlsUI();
  });
  $('tempRng').addEventListener('input', e => {
    state.cfg.temp = Number(e.target.value); $('tempVal').textContent = state.cfg.temp.toFixed(2); saveCfg();
  });
  $('topPRng').addEventListener('input', e => {
    state.cfg.top_p = Number(e.target.value); $('topPVal').textContent = state.cfg.top_p.toFixed(2); saveCfg();
  });
  $('maxTokSel').addEventListener('change', e => {
    state.cfg.max_tokens = Number(e.target.value); $('maxTokVal').textContent = String(state.cfg.max_tokens); saveCfg();
  });
  $('resetDefBtn').onclick = () => {
    state.cfg.temp = Number((state.health.default_temp || 0.6).toFixed(2));
    state.cfg.top_p = Number((state.health.default_top_p || 0.95).toFixed(2));
    state.cfg.max_tokens = 8192;
    if (isDory2Model()) {
      state.cfg.dory_loops = state.health.dory_default_loops || 2;
      state.cfg.dory_think = false;
      state.cfg.dory_think_budget = state.health.default_think_budget || 2048;
      state.cfg.dory_loop_exit = true;
    }
    saveCfg(); syncControlsUI(); toast('Reset to model defaults');
  };
  $('presetRow').addEventListener('click', e => {
    const b = e.target.closest('button[data-preset]');
    if (!b) return;
    const p = b.dataset.preset;
    state.cfg.preset = p;
    state.cfg.sys = SYS_PRESETS[p] || '';
    saveCfg(); syncControlsUI();
  });
  $('sysPrompt').addEventListener('input', e => {
    state.cfg.sys = e.target.value; state.cfg.preset = ''; saveCfg();
    document.querySelectorAll('#presetRow button').forEach(b => b.classList.remove('on'));
  });

  $('newChatBtn').onclick = () => {
    if (state.activeJob) stopJob();
    const c = { id: uid(), title: 'New Chat', ts: Date.now(), sys: state.cfg.sys || '', messages: [] };
    state.chats.unshift(c); state.activeId = c.id; state.editingMsgId = '';
    saveChats(); renderChatList(); renderMessages(true); closeMobileOverlays(); inp.focus();
  };
  $('refreshModelsBtn').onclick = () => { loadModels(); toast('Models rescanned'); };
  if ($('refreshLorasBtn')) $('refreshLorasBtn').onclick = () => { loadLoras(); toast('LoRAs rescanned'); };
  if (applyLorasBtn) applyLorasBtn.onclick = () => applyLorasToLlm();
  if (clearLorasBtn) clearLorasBtn.onclick = () => {
    state.loraSelTouched = true;
    for (const [, v] of state.loraSel) v.enabled = false;
    renderLoras();
  };
  if ($('imgRefBtn') && imgRefIn) $('imgRefBtn').onclick = () => imgRefIn.click();
  if (imgRefIn) imgRefIn.onchange = () => {
    const f = imgRefIn.files && imgRefIn.files[0];
    imgRefIn.value = '';
    if (!f) return;
    if (f.size > 10 * 1024 * 1024) { toast('Ref image exceeds 10 MB cap', true); return; }
    const rd = new FileReader();
    rd.onload = () => {
      const u = String(rd.result || '');
      if (!isSafeDataImageUri(u)) { toast('Unsupported ref image format', true); return; }
      state.imgRefDataUrl = u;
      state.imgRefName = f.name || 'ref.png';
      if (imgRefLbl) imgRefLbl.textContent = state.imgRefName;
      if (imgRefClr) imgRefClr.style.display = 'inline-flex';
    };
    rd.onerror = () => toast('Failed reading ref image', true);
    rd.readAsDataURL(f);
  };
  if (imgRefClr) imgRefClr.onclick = () => {
    state.imgRefDataUrl = ''; state.imgRefName = '';
    if (imgRefLbl) imgRefLbl.textContent = 'No I2I ref';
    imgRefClr.style.display = 'none';
  };
  if (imgGenBtn) imgGenBtn.onclick = () => generateImageFromUI();
  $('expMdBtn').onclick = exportMarkdown;
  $('drExpMd').onclick = exportMarkdown;
  $('expJsonBtn').onclick = exportJson;
  $('drExpJson').onclick = exportJson;
  $('resetSrvBtn').onclick = async () => {
    await apiFetch('/api/reset_cache', { method: 'POST' }).catch(() => {});
    sCache.textContent = 'IDLE'; sCache.className = 'v dim'; cCache.classList.remove('hit');
    toast('Server KV cache cleared');
  };
  $('clearChatBtn').onclick = async () => {
    if (state.activeJob) await stopJob();
    const c = getActiveChat(); c.messages = []; c.title = 'New Chat'; c.ts = Date.now();
    saveChats(); renderChatList(); renderMessages(true); closeMobileOverlays();
    toast('Active chat cleared');
  };

  // Attachments & Drag/Drop
  $('attBtn').onclick = () => fileIn.click();
  fileIn.onchange = () => { addFiles(fileIn.files); fileIn.value = ''; };
  let dragDepth = 0;
  const pane = $('mainPane');
  pane.addEventListener('dragenter', e => { e.preventDefault(); dragDepth++; dropOv.classList.add('show'); });
  pane.addEventListener('dragover',  e => { e.preventDefault(); });
  pane.addEventListener('dragleave', () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) dropOv.classList.remove('show'); });
  pane.addEventListener('drop', e => {
    e.preventDefault(); dragDepth = 0; dropOv.classList.remove('show');
    if (e.dataTransfer && e.dataTransfer.files) addFiles(e.dataTransfer.files);
  });
  inp.addEventListener('paste', e => { /* [v2.0-vision] clipboard image paste */
    if (!e.clipboardData || !e.clipboardData.items) return;
    const imgFiles = [];
    for (const it of e.clipboardData.items) {
      if (it.kind === 'file' && it.type && it.type.startsWith('image/')) {
        const f = it.getAsFile(); if (f) imgFiles.push(f);
      }
    }
    if (imgFiles.length) { e.preventDefault(); addFiles(imgFiles); }
  });

  // Composer
  function autoGrow() { inp.style.height = 'auto'; inp.style.height = Math.min(180, Math.max(42, inp.scrollHeight)) + 'px'; }
  inp.addEventListener('input', autoGrow);
  inp.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); $('f').requestSubmit(); }
  });
  stp.onclick = () => stopJob();
  $('f').addEventListener('submit', e => {
    e.preventDefault();
    if (state.activeJob || state.switching) return;
    const raw = inp.value.trim();
    const full = composeWithAttachments(raw);
    const sendImgs = state.images.map(im => im.dataUrl).filter(isSafeDataImageUri); /* [v2.0-vision] */
    if (!full && !sendImgs.length) return;
    inp.value = ''; autoGrow();
    state.attachments = []; state.images = []; renderAttachments();
    state.lastImages = sendImgs;
    const chat = getActiveChat();
    if (!chat.messages.length) chat.title = (raw || (sendImgs.length ? 'Image prompt' : 'Attached file')).replace(/\s+/g, ' ').slice(0, 48);
    chat.ts = Date.now();
    const userDisp = sendImgs.length ? ((full ? full + '\n' : '') + '[' + sendImgs.length + ' image(s) attached]') : full;
    chat.messages.push({ id: uid(), role: 'user', content: userDisp, ts: Date.now() });
    saveChats(); renderChatList(); renderMessages(true);
    startGeneration(chat).finally(() => { state.lastImages = []; });
  });

  // Resume cleanly on iOS Safari wake
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && state.activeJob) {
      if (state.pollTimer) clearTimeout(state.pollTimer);
      pollOnce();
    }
  });

  async function fetchHealth() {
    try {
      const r = await fetch('/health', { cache: 'no-store' });
      if (!r.ok) return;
      const d = await r.json();
      updateHudFromHealth(d);
    } catch (_) {}
  }

  async function boot() {
    loadState();
    syncControlsUI();
    renderChatList();
    renderMessages(true);
    await fetchHealth();
    await loadModels();
    await loadLoras();

    const saved = lsGet(LS_JOB, null);
    if (saved && saved.job_id) {
      try {
        const r = await apiFetch('/api/poll?id=' + saved.job_id, { cache: 'no-store' });
        const j = await r.json();
        if (j.job_id === saved.job_id && (j.phase === 'prefill' || j.phase === 'stream' || ((j.phase === 'done' || j.phase === 'stopped') && j.text))) {
          state.activeId = saved.chat_id || state.activeId;
          const chat = getActiveChat();
          let aMsg = chat.messages.find(m => m.id === saved.msg_id);
          if (!aMsg) {
            aMsg = { id: saved.msg_id || uid(), role: 'assistant', raw: '', content: '', ts: Date.now(), thinkStarted: !!saved.think };
            chat.messages.push(aMsg);
          }
          if (j.phase === 'prefill' || j.phase === 'stream') {
            state.activeJob = saved.job_id;
            state.activeMsgId = aMsg.id;
            applyPollToHud(j, aMsg);
            setRunning(true); renderChatList(); renderMessages(true);
            pollOnce();
          } else {
            applyPollToHud(j, aMsg);
            saveChats(); lsDel(LS_JOB); renderChatList(); renderMessages(true);
          }
        } else {
          lsDel(LS_JOB);
        }
      } catch (_) {}
    }
  }

  boot();
})();
</script>
</body>
</html>)HTML";

} // namespace orochi
