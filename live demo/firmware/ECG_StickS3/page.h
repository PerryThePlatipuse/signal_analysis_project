#pragma once
const char PAGE[] PROGMEM = R"PAGE(<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ECG Studio</title>
<style>
:root {
  color-scheme: light;
  --bg: #f4f6f3;
  --panel: #ffffff;
  --text: #243834;
  --muted: #596e69;
  --line: #d7e1dc;
  --teal: #176b60;
  --teal-hover: #10584e;
  --teal-soft: #e8f3ed;
  --red: #a63c43;
  --red-soft: #faeeee;
  --focus: #196e9b;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text); font: 15px/1.5 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
.wrap { max-width: 1180px; margin: auto; padding: 32px 28px 48px; }
header { display: flex; align-items: center; gap: 12px; padding-bottom: 20px; margin-bottom: 30px; border-bottom: 1px solid var(--line); }
.brand { display: flex; align-items: center; gap: 9px; color: #284840; font-size: 13px; font-weight: 750; letter-spacing: .1em; white-space: nowrap; }
.brand span { display: inline-flex; align-items: center; justify-content: center; width: 30px; height: 30px; color: var(--teal); background: var(--teal-soft); border-radius: 9px; font-size: 17px; }
.pill { border: 1px solid var(--line); border-radius: 99px; background: #f9fbf9; color: var(--muted); padding: 7px 12px; font-size: 12px; white-space: nowrap; }
.language-picker { margin-left: auto; max-width: 125px; background: var(--panel); color: var(--text); border: 1px solid #c9d8d0; border-radius: 9px; padding: 7px 10px; font: inherit; font-size: 13px; }
.hero { margin-bottom: 22px; }
.hero h1 { margin: 0 0 6px; color: #203d35; font-size: clamp(27px, 3.2vw, 38px); line-height: 1.18; letter-spacing: -.035em; font-weight: 700; }
.hero p, .sub { color: var(--muted); line-height: 1.55; }
.hero p { margin: 0; }
.stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 0 0 16px; }
.card, .chart { background: var(--panel); border: 1px solid var(--line); border-radius: 15px; padding: 20px; }
.stats .card { padding: 17px 19px; }
.label { color: var(--muted); font-size: 11px; font-weight: 650; letter-spacing: .07em; text-transform: uppercase; }
.value { color: var(--text); font-size: 22px; font-weight: 700; line-height: 1.25; margin-top: 9px; font-variant-numeric: tabular-nums; }
.filters { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 15px; }
.filter { display: inline-flex; align-items: center; gap: 8px; padding: 8px 11px; border: 1px solid var(--line); border-radius: 9px; color: #3d5952; background: #f9fbf9; font-size: 13px; cursor: pointer; }
.filter:hover { border-color: #9ebdb0; background: #f0f7f3; }
.filter input { accent-color: var(--teal); width: 16px; height: 16px; margin: 0; }
.timeline { display: flex; align-items: center; flex-wrap: wrap; gap: 12px; margin-top: 16px; }
.timeline label { color: #435d54; font-size: 13px; }
.timeline input[type=range] { accent-color: var(--teal); width: min(240px, 45vw); }
.timeline input[type=checkbox] { accent-color: var(--teal); }
.timeline output { color: var(--teal); font-weight: 650; font-variant-numeric: tabular-nums; min-width: 40px; }
.chart-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; }
.chart h2 { font-size: 18px; margin: 0; }
.chart .sub { font-size: 13px; margin: 4px 0 0; }
canvas { display: block; width: 100%; height: 280px; margin-top: 18px; border: 1px solid #e0ebe5; border-radius: 10px; background: #f9fcfa; }
.actions { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-top: 20px; }
button { border: 1px solid transparent; border-radius: 9px; padding: 11px 17px; background: var(--teal); color: #fff; font: inherit; font-size: 14px; font-weight: 650; cursor: pointer; }
button:not(:disabled):hover { background: var(--teal-hover); }
button.stop { background: var(--red); color: #fff; }
button.stop:not(:disabled):hover { background: #883039; }
button.secondary { background: #f5f8f6; border-color: #cddbd3; color: #315148; }
button.secondary:not(:disabled):hover { background: #eaf3ed; border-color: #a7c3b4; }
button:disabled { background: #e5ebe7; border-color: #e5ebe7; color: #74877e; cursor: default; opacity: 1; }
input:not([type=checkbox]):not([type=range]):not([type=file]), select { color: var(--text); background: #fff; border: 1px solid #c9d8d0; border-radius: 9px; padding: 10px 12px; font: inherit; }
input::placeholder { color: #758a80; opacity: 1; }
:focus-visible { outline: 3px solid var(--focus); outline-offset: 3px; }
.hint { color: var(--muted); font-size: 13px; line-height: 1.55; }
.alert { color: #9a5c1e; }
details summary { color: #31564b; font-weight: 650; cursor: pointer; }
#wifi { display: flex; flex-wrap: wrap; gap: 8px; }
#wifi input { min-width: 170px; }
@media (max-width: 720px) { .wrap { padding: 22px 16px 36px; } header { gap: 8px; flex-wrap: wrap; } .stats { grid-template-columns: repeat(2, minmax(0, 1fr)); } canvas { height: 220px; } }
</style></head><body><main class="wrap"><header><div class="brand"><span>♥</span> ECG STUDIO</div><div class="pill" id="connection">Подключение…</div></header><section class="hero"><h1>Сигнал в реальном времени</h1><p>Учебная запись ЭКГ с ESP32</p></section><div class="stats"><div class="card"><div class="label">Режим</div><div class="value" id="mode">Ожидание</div></div><div class="card"><div class="label">Пульс · оценка</div><div class="value" id="bpm">— <small style="font-size:12px;color:#596e69">уд/мин</small></div><div class="sub" id="bpm-status" style="font-size:11px">Ожидание сигнала</div></div><div class="card"><div class="label">Частота выборки</div><div class="value">250 Гц</div></div><div class="card"><div class="label">Длительность записи</div><div class="value" id="duration">00:00</div></div></div><section class="chart"><div class="chart-head"><div><h2 id="chart-title">ЭКГ · сигнал</h2><p class="sub" id="chart-subtitle">Последние 8 секунд · относительный масштаб</p></div><div class="pill" id="adc">ADC —</div></div><canvas id="plot"></canvas><div class="timeline"><button id="pause-chart" class="secondary" type="button" aria-pressed="false">Пауза графика</button><label for="window-seconds">Окно по времени</label><input id="window-seconds" type="range" min="2" max="20" step="1" value="8" aria-label="Длина окна в секундах"><output id="window-label" for="window-seconds">8 с</output><span class="hint" id="pause-hint">Пауза останавливает график, не запись</span></div><div class="filters"><label class="filter"><input type="checkbox" id="ecg-filter" checked> ЭКГ · Баттерворт 0,5–40 Гц</label><label class="filter"><input type="checkbox" id="highpass"> Убрать дрейф · 0,5 Гц</label><label class="filter"><input type="checkbox" id="lowpass"> Уменьшить шум · 35 Гц</label><label class="filter"><input type="checkbox" id="notch"> Сетевая помеха · 50 Гц</label></div><div class="actions"><button id="bleconnect" class="secondary" style="display:none">Подключить Bluetooth</button><button id="record" disabled>Начать запись</button><button class="secondary" id="download" disabled>Скачать CSV</button><span class="hint" id="count">Запись сохраняется в этой вкладке.</span></div><p class="hint alert" id="warning"></p></section><details class="card" style="margin-top:16px"><summary>Подключить плату к домашней Wi-Fi-сети</summary><p class="hint">Сеть должна работать на частоте 2,4 ГГц. После сохранения верните ноутбук в эту сеть и откройте LAN-адрес платы. Узнайте его на экране M5Stick или в USB-консоли ESP32-C3.</p><form id="wifi"><input name="ssid" placeholder="Название Wi-Fi" maxlength="32" required><input name="password" type="password" placeholder="Пароль сети" maxlength="63"><button type="submit">Подключить</button></form><p class="hint" id="wifi-status"></p></details></main>
<script>
let cursor=0, initialized=false, busy=false, live=[], recorded=[], recording=false, lostTotal=0, missedFirst=null, missedNow=0, lastOK=0, latestUs=0;
const useBLE=new URLSearchParams(location.search).has('ble'); let bleCommand=null, bleDevice=null, bleLastSeq=null;
const $=id=>document.getElementById(id), cv=$('plot'), ctx=cv.getContext('2d');
$('wifi').onsubmit=async e=>{e.preventDefault();try{let r=await fetch('/api/wifi',{method:'POST',body:new URLSearchParams(new FormData(e.target))});if(!r.ok)throw Error();$('wifi-status').textContent='Настройки сохранены. Дождитесь подключения платы и верните ноутбук в домашнюю сеть.';e.target.elements.password.value=''}catch(e){$('wifi-status').textContent='Не удалось сохранить настройки.'}};
// Causal second-order Butterworth sections, designed for nominal 250 Hz.
// Cascading a 0.5 Hz high-pass and 40 Hz low-pass yields the monitoring filter.
function butterSection(kind, cutoff, initial){
  const w=2*Math.PI*cutoff/250, c=Math.cos(w), a=Math.sin(w)/Math.SQRT2, d=1+a;
  const b0=(kind==='high'?(1+c):(1-c))/(2*d), b1=(kind==='high'?-(1+c):(1-c))/d, b2=b0;
  const a1=-2*c/d, a2=(1-a)/d;
  let x1=initial,x2=initial,y1=kind==='high'?0:initial,y2=y1;
  return x=>{const y=b0*x+b1*x1+b2*x2-a1*y1-a2*y2;x2=x1;x1=x;y2=y1;y1=y;return y};
}
function filterSignal(rows, opts){
  if(!rows.length)return [];
  let hpPrev=0, prevX=rows[0][2], lp=opts.high?0:rows[0][2], x1=0,x2=0,y1=0,y2=0;
  const w=2*Math.PI*50/250, alpha=Math.sin(w)/(2*20), norm=1+alpha;
  const b0=1/norm,b1=-2*Math.cos(w)/norm,b2=b0,a1=b1,a2=(1-alpha)/norm;
  let high=butterSection('high',.5,rows[0][2]), low=butterSection('low',40,0);
  return rows.map((r,i)=>{
    const dt=i?Math.max(.001,Math.min(.02,(r[1]-rows[i-1][1])/1e6)):.004;
    let x=r[2];
    if(opts.ecg){
      if(i&&(r[0]!==rows[i-1][0]+1 || r[1]-rows[i-1][1]>12000 || r[1]<=rows[i-1][1])){high=butterSection('high',.5,x);low=butterSection('low',40,0)}
      x=low(high(x));
    }
    if(opts.high){const a=1/(1+2*Math.PI*.5*dt);hpPrev=a*(hpPrev+x-prevX);prevX=x;x=hpPrev;}
    if(opts.low){const a=dt/(dt+1/(2*Math.PI*35));lp+=a*(x-lp);x=lp;}
    if(opts.notch){const y=b0*x+b1*x1+b2*x2-a1*y1-a2*y2;x2=x1;x1=x;y2=y1;y1=y;x=y;}
    return x;
  });
}
// Simple educational detector: band-pass 5–20 Hz, smoothed energy, adaptive peaks.
function estimateBpm(rows){
  if(rows.length<750)return {bpm:null,why:'Нужно больше данных'};
  let clipped=0, gaps=0, hp=0, lp=0, prev=rows[0][2], energy=0, env=[];
  for(let i=0;i<rows.length;i++){
    const r=rows[i], dt=i?(r[1]-rows[i-1][1])/1e6:.004;
    if(r[2]<10||r[2]>4085)clipped++;
    if(i&&(dt<=0||dt>.012||r[0]!==rows[i-1][0]+1))gaps++;
    const step=Math.max(.001,Math.min(.02,dt));
    hp=(1/(1+2*Math.PI*5*step))*(hp+r[2]-prev); prev=r[2];
    lp+=(step/(step+1/(2*Math.PI*20)))*(hp-lp);
    energy+=(step/(step+.08))*(lp*lp-energy);env.push(energy);
  }
  if(clipped/rows.length>.02)return {bpm:null,why:'Сигнал за пределами АЦП'};
  if(gaps>2)return {bpm:null,why:'Пропуски в данных'};
  let sorted=env.slice().sort((a,b)=>a-b), floor=sorted[Math.floor(sorted.length*.5)], peak=sorted[Math.floor(sorted.length*.98)];
  if(peak<16||peak<floor*2.5)return {bpm:null,why:'Слабый или шумный сигнал'};
  const threshold=floor+(peak-floor)*.36; let candidates=[];
  for(let i=1;i<env.length-1;i++)if(env[i]>threshold&&env[i]>=env[i-1]&&env[i]>env[i+1]){
    const t=rows[i][1], last=candidates[candidates.length-1];
    if(last && t-last.t<320000){if(env[i]>last.e)candidates[candidates.length-1]={t,e:env[i]};}
    else candidates.push({t,e:env[i]});
  }
  if(candidates.length<4||rows.at(-1)[1]-candidates.at(-1).t>2000000)return {bpm:null,why:'Недостаточно ударов'};
  let intervals=[];for(let i=1;i<candidates.length;i++)intervals.push((candidates[i].t-candidates[i-1].t)/1e6);
  let ordered=intervals.slice().sort((a,b)=>a-b), median=ordered[Math.floor(ordered.length/2)];
  if(median<.33||median>1.5||intervals.some(x=>Math.abs(x-median)>median*.3))return {bpm:null,why:'Нестабильный сигнал'};
  return {bpm:Math.round(60/median),why:'Оценка по последним 8 с'};
}
let lastAnalysis=0, lastDraw=0, pausedRows=null, scaleMid=null, scaleSpread=null;
const maxWindowUs=20e6;
function chartRows(rows, seconds){if(!rows.length)return [];const end=rows.at(-1)[1];return rows.filter(r=>r[1]<=end && end-r[1]<=seconds*1e6)}
$('window-seconds').addEventListener('input',()=>{ $('window-label').textContent=$('window-seconds').value+' с';lastDraw=0;});
$('pause-chart').addEventListener('click',()=>{pausedRows=pausedRows===null?live.slice():null;const paused=pausedRows!==null;$('pause-chart').textContent=paused?'Продолжить график':'Пауза графика';$('pause-chart').setAttribute('aria-pressed',String(paused));$('pause-hint').textContent=paused?'График на паузе · сбор и запись продолжаются':'Пауза останавливает график, не запись';lastDraw=0;});
function analyse(){
  if(useBLE && Date.now()-lastOK>2500)live=[];
  const result=estimateBpm(chartRows(live,8));
  $('bpm').innerHTML=(result.bpm===null?'—':result.bpm)+' <small style="font-size:12px;color:#596e69">уд/мин</small>';
  $('bpm-status').textContent=result.why;
}
for(const id of ['ecg-filter','highpass','lowpass','notch'])$(id).addEventListener('change',()=>{
  if(id==='ecg-filter'&&$('ecg-filter').checked){$('highpass').checked=false;$('lowpass').checked=false}
  if((id==='highpass'||id==='lowpass')&&$(id).checked)$('ecg-filter').checked=false;
  scaleMid=null;scaleSpread=null;lastDraw=0;
});
function draw(){
  requestAnimationFrame(draw);
  const now=performance.now();
  if(now-lastAnalysis>500){analyse();lastAnalysis=now}
  if(now-lastDraw<40)return;
  lastDraw=now;
  const seconds=Number($('window-seconds').value);
  const sourceRows=pausedRows===null?live:pausedRows;
  const displayRows=chartRows(sourceRows,seconds);
  $('chart-subtitle').textContent=(pausedRows===null?'Последние ':'Пауза · окно ')+seconds+' с · относительный масштаб';
  const opts={ecg:$('ecg-filter').checked,high:$('highpass').checked,low:$('lowpass').checked,notch:$('notch').checked};
  const filtered=filterSignal(sourceRows,opts);
  const displayValues=filtered.slice(filtered.length-displayRows.length);
  $('chart-title').textContent=opts.ecg||opts.high||opts.low||opts.notch?'ЭКГ · с фильтрами':'ЭКГ · сырой сигнал';
  const dpr=devicePixelRatio||1,w=cv.clientWidth,h=cv.clientHeight;
  if(cv.width!==Math.round(w*dpr)||cv.height!==Math.round(h*dpr)){cv.width=w*dpr;cv.height=h*dpr}
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
  // ECG-style grid: large vertical squares are 0.2 seconds, small ones 0.04.
  const minorX=w*.04/seconds, majorX=minorX*5, minorY=10;
  ctx.lineWidth=0.5;ctx.strokeStyle='#d7e9e7';ctx.beginPath();
  if(minorX>=3)for(let x=w%minorX;x<w;x+=minorX){ctx.moveTo(x,0);ctx.lineTo(x,h)}
  for(let y=0;y<h;y+=minorY){ctx.moveTo(0,y);ctx.lineTo(w,y)}ctx.stroke();
  ctx.lineWidth=0.8;ctx.strokeStyle='#afd2cf';ctx.beginPath();
  for(let x=w%majorX;x<w;x+=majorX){ctx.moveTo(x,0);ctx.lineTo(x,h)}
  for(let y=0;y<h;y+=minorY*5){ctx.moveTo(0,y);ctx.lineTo(w,y)}ctx.stroke();
  if(displayRows.length>1){
    const vals=displayValues.slice().sort((a,b)=>a-b),targetMid=vals[Math.floor(vals.length/2)], targetSpread=Math.max(50,vals[Math.floor(vals.length*.95)]-vals[Math.floor(vals.length*.05)]),end=displayRows.at(-1)[1];
    if(scaleMid===null){scaleMid=targetMid;scaleSpread=targetSpread}else{scaleMid+=(targetMid-scaleMid)*.06;scaleSpread+=(targetSpread-scaleSpread)*.06}
    const mid=scaleMid, spread=scaleSpread;
    ctx.beginPath();ctx.strokeStyle='#b7302f';ctx.lineWidth=1.4;
    displayRows.forEach((v,i)=>{const x=w-(end-v[1])/(seconds*1e6)*w,y=Math.max(2,Math.min(h-2,h/2-(displayValues[i]-mid)/spread*h*.6));if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y)});ctx.stroke();
  }
}requestAnimationFrame(draw);
function refresh(){ $('mode').textContent=recording?'● Запись':'Просмотр';$('mode').style.color=recording?'#a63c43':'#176b60';$('record').textContent=recording?'Остановить запись':'Начать запись';$('record').className=recording?'stop':'';$('download').disabled=!recorded.length;let sec=recorded.length?Math.floor((recorded.at(-1)[1]-recorded[0][1])/1e6):0;$('duration').textContent=String(Math.floor(sec/60)).padStart(2,'0')+':'+String(sec%60).padStart(2,'0');$('count').textContent=recorded.length?`Точек в записи: ${recorded.length}. Скачайте CSV до закрытия вкладки.`:'Запись сохраняется в этой вкладке.';let issues=[];if(lostTotal)issues.push(`Потеряно при передаче: ${lostTotal} отсчётов`);if(missedFirst!==null && missedNow>missedFirst)issues.push(`Пропущено платой: ${missedNow-missedFirst} отсчётов`);$('warning').textContent=issues.join(' · ')}
async function poll(){if(busy)return;busy=true;try{let r=await fetch('/api/data?after='+cursor,{cache:'no-store'});if(!r.ok)throw Error();let d=await r.json();lastOK=Date.now();$('connection').textContent='● Плата подключена';$('connection').style.color='#176b60';$('record').disabled=false;if(!initialized){cursor=d.next;initialized=true;recording=d.recording;missedFirst=d.missed;refresh();return}lostTotal+=d.lost;missedNow=d.missed;for(const s of d.samples){if(latestUs && s[1]<latestUs && latestUs-s[1]>2e9){live=[]}latestUs=s[1];live.push(s);if(s[3])recorded.push(s)}if(live.length){let end=live.at(-1)[1];live=live.filter(s=>end-s[1]<=maxWindowUs && end>=s[1]);$('adc').textContent='ADC '+live.at(-1)[2]}cursor=d.next;recording=d.recording;refresh()}catch(e){if(Date.now()-lastOK>1500){$('connection').textContent='● Нет связи с платой';$('connection').style.color='#9a5c1e';$('record').disabled=true;live=[];analyse()}}finally{busy=false}}if(!useBLE){setInterval(poll,150);poll()} else {
  $('bleconnect').style.display='inline-block'; $('connection').textContent='Bluetooth не подключён';
  $('bleconnect').onclick=async()=>{try{
    bleDevice=await navigator.bluetooth.requestDevice({filters:[{services:['54f00001-9a9f-4aa2-b170-2d117753b001']}]});
    bleDevice.addEventListener('gattserverdisconnected',()=>{$('connection').textContent='Bluetooth отключён';$('record').disabled=true;bleCommand=null;live=[];analyse()});
    const gatt=await bleDevice.gatt.connect(), service=await gatt.getPrimaryService('54f00001-9a9f-4aa2-b170-2d117753b001');
    bleCommand=await service.getCharacteristic('54f00003-9a9f-4aa2-b170-2d117753b001');
    const data=await service.getCharacteristic('54f00002-9a9f-4aa2-b170-2d117753b001');
    data.addEventListener('characteristicvaluechanged',e=>{lastOK=Date.now();const v=e.target.value;if(v.byteLength!==15)return;const seq=v.getUint32(0,true), us=v.getUint32(4,true), delta=v.getUint16(8,true), flags=v.getUint8(14);
      if(bleLastSeq!==null && seq>bleLastSeq+1)lostTotal+=seq-bleLastSeq-1; bleLastSeq=seq+1;
      for(const row of [[seq,us,v.getUint16(10,true),flags&1],[seq+1,(us+delta)>>>0,v.getUint16(12,true),flags&2?1:0]]){if(latestUs && row[1]<latestUs && latestUs-row[1]>2e9)live=[];latestUs=row[1];live.push(row);if(row[3])recorded.push(row)}
      let end=live.at(-1)[1];while(live.length && (end-live[0][1]>maxWindowUs || end<live[0][1]))live.shift();$('adc').textContent='ADC '+live.at(-1)[2];recording=!!(flags&2);refresh();
    });await data.startNotifications();bleLastSeq=null;$('record').disabled=false;$('connection').textContent='● Bluetooth подключён';$('connection').style.color='#176b60';$('bleconnect').textContent='Переподключить';
  }catch(e){$('connection').textContent='Ошибка Bluetooth';$('warning').textContent=String(e)}};
}
$('record').onclick=async()=>{if(!recording && recorded.length&&!confirm('Начать новую запись? Скачайте текущую запись до продолжения.'))return;if(!recording){recorded=[];lostTotal=0;missedFirst=missedNow}try{if(useBLE){if(!bleCommand)throw Error('Bluetooth отключён');await bleCommand.writeValue(new TextEncoder().encode(recording?'0':'1'))}else{await fetch('/api/record?on='+(recording?'0':'1'),{method:'POST'});await poll()}}catch(e){alert('Нет связи с платой')}};
$('download').onclick=()=>{if(!recorded.length)return;let first=recorded[0][1], wrap=0, prev=first;let rows=['sequence,time_us,elapsed_us,adc_raw'];for(const s of recorded){if(s[1]<prev && prev-s[1]>2e9)wrap+=4294967296;prev=s[1];rows.push(`${s[0]},${s[1]},${s[1]+wrap-first},${s[2]}`)}let blob=new Blob([rows.join('\n')+'\n'],{type:'text/csv'}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='ecg-'+new Date().toISOString().replaceAll(':','-')+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
</script><script>
(() => {
  const dict = {
    'Подключение…':['Connecting…','正在连接…'], 'Сигнал в реальном времени':['Live signal','实时信号'], 'Учебная запись ЭКГ с ESP32':['Educational ECG recording with ESP32','使用 ESP32 进行心电教学记录'],
    'Режим':['Mode','模式'], 'Ожидание':['Waiting','等待中'], 'Пульс · оценка':['Heart rate · estimate','心率 · 估计值'], 'Ожидание сигнала':['Waiting for signal','等待信号'], 'уд/мин':['bpm','次/分钟'], 'Частота выборки':['Sample rate','采样率'], '250 Гц':['250 Hz','250 Hz'], 'Длительность записи':['Recording duration','记录时长'],
    'ЭКГ · сигнал':['ECG · signal','心电信号'], 'ЭКГ · с фильтрами':['ECG · filtered','心电信号 · 已滤波'], 'ЭКГ · сырой сигнал':['ECG · raw','心电信号 · 原始数据'], 'Последние 8 секунд · относительный масштаб':['Last 8 seconds · relative scale','最近 8 秒 · 相对刻度'], 'Пауза графика':['Pause graph','暂停图表'], 'Продолжить график':['Resume graph','继续图表'], 'Окно по времени':['Time window','时间窗口'], 'Пауза останавливает график, не запись':['Pause freezes the graph, not recording','暂停图表不会停止记录'], 'График на паузе · сбор и запись продолжаются':['Graph paused · acquisition and recording continue','图表已暂停 · 采集与记录继续'],
    'ЭКГ · Баттерворт 0,5–40 Гц':['ECG · Butterworth 0.5–40 Hz','心电 · 巴特沃斯 0.5–40 Hz'], 'Убрать дрейф · 0,5 Гц':['Remove drift · 0.5 Hz','去除基线漂移 · 0.5 Hz'], 'Уменьшить шум · 35 Гц':['Reduce noise · 35 Hz','降低噪声 · 35 Hz'], 'Сетевая помеха · 50 Гц':['Mains interference · 50 Hz','工频干扰 · 50 Hz'],
    'Подключить Bluetooth':['Connect Bluetooth','连接蓝牙'], 'Переподключить':['Reconnect','重新连接'], 'Начать запись':['Start recording','开始记录'], 'Остановить запись':['Stop recording','停止记录'], 'Скачать CSV':['Download CSV','下载 CSV'], 'Запись сохраняется в этой вкладке.':['The recording is stored in this tab.','记录保存在当前标签页中。'],
    'Подключить плату к домашней Wi-Fi-сети':['Connect the device to home Wi-Fi','将设备连接到家庭 Wi-Fi'], 'Сеть должна работать на частоте 2,4 ГГц. После сохранения верните ноутбук в эту сеть и откройте LAN-адрес платы. Узнайте его на экране M5Stick или в USB-консоли ESP32-C3.':['The network must use 2.4 GHz. Reconnect your laptop and open the device LAN address, shown on M5Stick or in the ESP32-C3 USB console.','网络须使用 2.4 GHz。将电脑重新连接到该网络，并打开设备的局域网地址；地址显示在 M5Stick 屏幕或 ESP32-C3 USB 控制台中。'], 'Подключить':['Connect','连接'], 'Настройки сохранены. Дождитесь подключения платы и верните ноутбук в домашнюю сеть.':['Settings saved. Wait for the device to connect, then reconnect the laptop to your home network.','设置已保存。请等待设备连接，然后将电脑重新连接到家庭网络。'], 'Не удалось сохранить настройки.':['Could not save settings.','无法保存设置。'],
    'Нужно больше данных':['More data needed','需要更多数据'], 'Сигнал за пределами АЦП':['Signal outside ADC range','信号超出 ADC 范围'], 'Пропуски в данных':['Missing samples','数据有缺失'], 'Слабый или шумный сигнал':['Weak or noisy signal','信号微弱或噪声过大'], 'Недостаточно ударов':['Not enough beats','心跳次数不足'], 'Нестабильный сигнал':['Unstable signal','信号不稳定'], 'Оценка по последним 8 с':['Estimate from the last 8 s','根据最近 8 秒估算'],
    '● Запись':['● Recording','● 正在记录'], 'Просмотр':['Monitoring','监测中'], '● Плата подключена':['● Device connected','● 设备已连接'], '● Нет связи с платой':['● Device disconnected','● 设备未连接'], 'Bluetooth не подключён':['Bluetooth not connected','蓝牙未连接'], 'Bluetooth отключён':['Bluetooth disconnected','蓝牙已断开'], '● Bluetooth подключён':['● Bluetooth connected','● 蓝牙已连接'], 'Ошибка Bluetooth':['Bluetooth error','蓝牙错误'], 'Нет связи с платой':['Device disconnected','设备未连接'], 'Начать новую запись? Скачайте текущую запись до продолжения.':['Start a new recording? Download the current recording before continuing.','开始新记录？继续前请先下载当前记录。'],
    'База и анализ':['Database and analysis','数据库与分析'], 'Сохраняйте измерения и сравнивайте новый сигнал с записями в базе. Модель работает на этом компьютере.':['Save measurements and compare a new signal with recordings in the database. The model runs on this computer.','保存测量结果，并将新信号与数据库中的记录进行比较。模型在本机运行。'], 'ECGFounder · эксперимент':['ECGFounder · experimental','ECGFounder · 实验性功能'],
    'Папка базы':['Database folder','数据库文件夹'], 'Укажите полный путь к существующей или новой папке.':['Enter the full path to an existing or new folder.','请输入现有或新文件夹的完整路径。'], 'Люди в базе':['People in the database','数据库中的人员'], 'Пока нет сохранённых людей':['No people saved yet','尚未保存人员'], 'Добавить измерение':['Add a measurement','添加测量记录'], 'Остановите запись, затем выберите человека или создайте нового. Нужно не менее 10 секунд.':['Stop recording, then select a person or create a new one. At least 10 seconds are required.','停止记录后，选择已有人员或创建新人员。记录至少需要 10 秒。'], 'Новый человек':['New person','新建人员'], 'Сохранить в базу':['Save to database','保存到数据库'], 'Рекомендуется несколько записей каждого человека в разные сеансы.':['Multiple recordings per person from different sessions are recommended.','建议在不同的测量时段为每个人保存多条记录。'],
    'Сравнить с базой':['Compare with database','与数据库比较'], 'Покажем самых похожих людей. Для вывода «совпадение не найдено» сначала нужен порог, проверенный на ваших записях.':['Shows the closest candidates. A threshold validated on your recordings is required to conclude “no match found”.','显示最相似的候选人。要得出“未找到匹配”，须先使用您的记录验证阈值。'], 'Сравнить сигнал':['Compare signal','比较信号'], 'Источник сигнала':['Signal source','信号来源'], 'По умолчанию используется текущая запись из вкладки. Можно выбрать ранее сохранённый CSV ECG Studio.':['By default, the current recording in this tab is used. You can also select a previously saved ECG Studio CSV.','默认使用当前标签页中的记录，也可选择之前保存的 ECG Studio CSV 文件。'], 'Загрузить CSV':['Load CSV','加载 CSV'], 'Источник: текущая запись':['Source: current recording','来源：当前记录'], 'Использовать текущую запись':['Use current recording','使用当前记录'],
    'База подключена · модель доступна':['Database connected · model available','数据库已连接 · 模型可用'], 'Файл модели не найден':['Model file not found','未找到模型文件'], 'База подключена':['Database connected','数据库已连接'], 'Папка базы подключена.':['Database folder connected.','数据库文件夹已连接。'], 'Сначала остановите запись.':['Stop the recording first.','请先停止记录。'], 'Сначала сделайте запись или загрузите CSV.':['Record a signal or load a CSV first.','请先记录信号或加载 CSV。'], 'Укажите имя нового человека.':['Enter a name for the new person.','请输入新人员的姓名。'], 'Обрабатываем сигнал и сохраняем запись. Первый запуск модели может занять время…':['Processing the signal and saving the recording. The first model load may take some time…','正在处理信号并保存记录。首次加载模型可能需要一些时间…'], 'Порог должен быть числом от −1 до 1.':['Threshold must be a number from −1 to 1.','阈值必须是 −1 到 1 之间的数字。'], 'Сравниваем с базой… Первый запуск модели может занять время.':['Comparing with the database… The first model load may take some time.','正在与数据库比较…首次加载模型可能需要一些时间。'], 'Порог не задан: личность и отсутствие совпадения не определены.':['No threshold set: identity and absence of a match are undetermined.','未设置阈值：无法确定身份或是否存在匹配。'], 'Совпадение не найдено по заданному порогу.':['No match found at the specified threshold.','按照指定阈值未找到匹配。'], 'Файл слишком большой.':['File is too large.','文件过大。'], 'Нужен CSV ECG Studio с sequence, elapsed_us и adc_raw.':['An ECG Studio CSV with sequence, elapsed_us and adc_raw is required.','需要包含 sequence、elapsed_us 和 adc_raw 列的 ECG Studio CSV 文件。'], 'В CSV есть пустые значения.':['The CSV contains empty values.','CSV 中存在空值。'], 'В CSV есть нечисловые значения.':['The CSV contains non-numeric values.','CSV 中存在非数值内容。'], 'Ошибка сервера':['Server error','服务器错误'],
    'Файл весов модели не найден. Следуйте инструкции в README.':['Model weights not found. Follow the README instructions.','未找到模型权重。请按照 README 中的说明操作。'], 'Веса не соответствуют архитектуре ECGFounder':['The weights do not match the ECGFounder architecture.','权重与 ECGFounder 架构不匹配。'], 'Нужна запись длительностью не менее 10 секунд (не более 10 минут).':['A recording of 10 seconds to 10 minutes is required.','记录长度须为 10 秒至 10 分钟。'], 'Неверные данные записи.':['Invalid recording data.','记录数据无效。'], 'Некорректные отсчёты АЦП.':['Invalid ADC samples.','ADC 采样值无效。'], 'В записи есть пропуски или сбой времени. Повторите запись.':['The recording has missing samples or invalid timing. Record again.','记录存在数据缺失或时间错误，请重新记录。'], 'Нестабильная частота записи. Повторите замер.':['Unstable sampling rate. Record again.','采样率不稳定，请重新测量。'], 'Запишите не менее 10 секунд сигнала.':['Record at least 10 seconds of signal.','请记录至少 10 秒的信号。'], 'Сигнал слишком слабый или плоский. Проверьте электроды.':['The signal is too weak or flat. Check the electrodes.','信号过弱或平坦，请检查电极。'], 'Не удалось обнаружить достаточно сердечных циклов. Повторите запись.':['Not enough heartbeats detected. Record again.','检测到的心搏不足，请重新记录。'], 'Неизвестный формат базы.':['Unknown database format.','未知的数据库格式。'], 'Некорректный идентификатор человека.':['Invalid person ID.','人员标识无效。'], 'Человек не найден в базе.':['Person not found in the database.','数据库中未找到该人员。'], 'Введите имя длиной до 100 символов.':['Enter a name of up to 100 characters.','请输入不超过 100 个字符的姓名。'], 'База пуста. Сначала добавьте запись человека.':['The database is empty. Add a person’s recording first.','数据库为空，请先添加人员记录。'], 'Эта запись уже есть в базе. Для сравнения сделайте новый замер.':['This recording is already in the database. Make a new recording for comparison.','此记录已在数据库中。请使用新记录进行比较。'], 'Повреждён вектор в базе.':['A vector in the database is damaged.','数据库中的特征向量已损坏。'], 'В базе нет совместимых записей.':['No compatible recordings in the database.','数据库中没有兼容的记录。'], 'Доступ запрещён':['Access denied','访问被拒绝'], 'Некорректный размер запроса.':['Invalid request size.','请求大小无效。'], 'Укажите полный путь к папке.':['Enter the full path to the folder.','请输入文件夹的完整路径。'], 'Указанный путь не является папкой.':['The specified path is not a folder.','指定路径不是文件夹。'], 'Ошибка модели или базы. Подробности в терминале.':['Model or database error. See the terminal for details.','模型或数据库错误，详情请查看终端。'],
    'Оценка сходства':['Similarity score','相似度分数'], 'Сигналы масштабируются отдельно.':['Signals are scaled separately.','信号分别缩放。'],
    'Модель сравнения':['Comparison model','比较模型'], 'Порог подбирается отдельно для каждой модели и устройства.':['The threshold must be calibrated separately for each model and device.','每种模型和设备都需要单独校准阈值。'], 'Неизвестная модель.':['Unknown model.','未知模型。'], 'Не найдены файлы CNN: model.pt и training.json.':['CNN files model.pt and training.json not found.','未找到 CNN 文件 model.pt 和 training.json。'], 'Конфигурация CNN не поддерживается.':['Unsupported CNN configuration.','不支持此 CNN 配置。'],
    'Графики из базы':['Database waveforms','数据库波形'], 'Выберите человека и запись. Можно наложить текущий или загруженный сигнал.':['Select a person and recording. You can overlay the current or imported signal.','选择人员和记录。可以叠加当前或导入的信号。'], 'Выберите человека':['Select a person','选择人员'], 'Выберите запись':['Select a recording','选择记录'], 'Показать график':['Show waveform','显示波形'], 'Наложить сигнал':['Overlay signal','叠加信号'], 'Сигналы масштабируются отдельно; начало записей не выравнивается по ударам.':['Signals are scaled separately; their starts are not aligned by heartbeat.','信号分别缩放；记录起点未按心搏对齐。'], 'Запись из базы':['Database recording','数据库记录'], 'Текущий сигнал':['Current signal','当前信号'], 'Окно записи':['Recording window','记录窗口'], 'Сначала выберите запись в базе.':['Select a database recording first.','请先选择数据库记录。'], 'График записи загружен.':['Recording waveform loaded.','记录波形已加载。'], 'Невозможно открыть запись.':['Could not open recording.','无法打开记录。'], 'Запись не найдена в базе.':['Recording not found in the database.','数据库中未找到记录。'],
    'Выберите запись из базы и добавьте для сравнения текущий сигнал, CSV или запись другого человека.':['Select a database recording and compare it with the current signal, a CSV, or another person’s recording.','选择数据库记录，然后与当前信号、CSV 或其他人的记录进行比较。'], 'Без наложения':['No overlay','不叠加'], 'Текущая запись или CSV':['Current recording or CSV','当前记录或 CSV'], 'Другая запись из базы':['Another database recording','数据库中的另一条记录'], 'Добавить для сравнения':['Add for comparison','添加以比较'], 'Обновить сигнал':['Refresh signal','刷新信号'], 'В CSV нет отсчётов.':['The CSV contains no samples.','CSV 中没有采样数据。'],
    'Сдвиг синего сигнала':['Blue signal shift','蓝色信号偏移'], 'Сбросить сдвиг':['Reset shift','重置偏移'], 'Минус — влево, плюс — вправо':['Negative moves left, positive moves right','负值向左，正值向右'],
  };
  const attrs = {
    'Длина окна в секундах':['Window length in seconds','时间窗口长度（秒）'], 'Название Wi-Fi':['Wi-Fi name','Wi-Fi 名称'], 'Пароль сети':['Network password','网络密码'], 'Путь к папке базы':['Database folder path','数据库文件夹路径'], '/Users/имя/ECG-Database':['/Users/name/ECG-Database','/Users/用户名/ECG-Database'], 'Человек':['Person','人员'], 'Имя нового человека':['New person’s name','新人员姓名'], 'Имя или псевдоним':['Name or alias','姓名或代号'], 'Проверенный порог (необязательно)':['Validated threshold (optional)','已验证的阈值（可选）'], 'Проверенный порог совпадения':['Validated matching threshold','已验证的匹配阈值'], 'Выберите человека':['Select a person','选择人员'], 'Выберите запись':['Select a recording','选择记录'], 'Графики сигналов':['Signal waveforms','信号波形'], 'Модель сравнения':['Comparison model','比较模型'], 'Сигнал для сравнения':['Signal to compare','用于比较的信号'], 'Выберите человека для сравнения':['Select a person to compare','选择用于比较的人员'], 'Выберите запись для сравнения':['Select a recording to compare','选择用于比较的记录'], 'Сдвиг синего сигнала в секундах':['Blue signal shift in seconds','蓝色信号偏移（秒）']
  };
  let lang='ru'; try { lang=localStorage.getItem('ecg-language') || 'ru'; } catch(_) {}
  if(!['ru','en','zh'].includes(lang))lang='ru';
  const originals=new WeakMap();
  const pick=(ru,en,zh)=>lang==='en'?en:lang==='zh'?zh:ru;
  function translateLine(text) {
    if(lang==='ru')return text;
    if(dict[text])return dict[text][lang==='en'?0:1];
    let m;
    if((m=text.match(/^Последние (\d+) с · относительный масштаб$/)))return pick(text,`Last ${m[1]} s · relative scale`,`最近 ${m[1]} 秒 · 相对刻度`);
    if((m=text.match(/^Пауза · окно (\d+) с · относительный масштаб$/)))return pick(text,`Paused · ${m[1]} s window · relative scale`,`已暂停 · ${m[1]} 秒窗口 · 相对刻度`);
    if((m=text.match(/^([+-]?[\d.]+) с$/)))return pick(text,`${m[1]} s`,`${m[1]} 秒`);
    if((m=text.match(/^Точек в записи: (\d+)\. Скачайте CSV до закрытия вкладки\.$/)))return pick(text,`Recorded samples: ${m[1]}. Download CSV before closing the tab.`,`记录采样数：${m[1]}。关闭标签页前请下载 CSV。`);
    if((m=text.match(/^Потеряно при передаче: (\d+) отсчётов$/)))return pick(text,`Lost in transmission: ${m[1]} samples`,`传输丢失：${m[1]} 个采样`);
    if((m=text.match(/^Пропущено платой: (\d+) отсчётов$/)))return pick(text,`Missed by device: ${m[1]} samples`,`设备遗漏：${m[1]} 个采样`);
    if((m=text.match(/^Записей: (\d+)$/)))return pick(text,`Recordings: ${m[1]}`,`记录数：${m[1]}`);
    if((m=text.match(/^Запись добавлена: (.+)\. Длительность ([\d.]+) с\.$/)))return pick(text,`Recording added: ${m[1]}. Duration ${m[2]} s.`,`已添加记录：${m[1]}。时长 ${m[2]} 秒。`);
    if((m=text.match(/^Источник: (.+) · отсчётов: (\d+)$/)))return pick(text,`Source: ${m[1]} · samples: ${m[2]}`,`来源：${m[1]} · 采样数：${m[2]}`);
    if((m=text.match(/^Кандидат выше заданного порога: (.+)\.$/)))return pick(text,`Candidate above threshold: ${m[1]}.`,`高于阈值的候选人：${m[1]}。`);
    if((m=text.match(/^(\d+\. .+: [-\d.]+) · записей: (\d+)$/)))return pick(text,`${m[1]} · recordings: ${m[2]}`,`${m[1]} · 记录数：${m[2]}`);
    if(text.includes(' · '))return text.split(' · ').map(translateLine).join(' · ');
    return text;
  }
  function translate(text) { return text.split('\n').map(line=>{const m=line.match(/^(\s*)(.*?)(\s*)$/);return m?m[1]+translateLine(m[2])+m[3]:line}).join('\n'); }
  function textNode(node, reset=false) {
    if(['SCRIPT','STYLE','TEXTAREA'].includes(node.parentElement?.tagName) || node.parentElement?.closest('[data-i18n-ignore]'))return;
    let data=originals.get(node), current=node.nodeValue;
    if(!data || (!reset && current!==data.output)){data={input:current,output:current};originals.set(node,data)}
    const next=translate(data.input);data.output=next;if(current!==next)node.nodeValue=next;
  }
  function subtree(root, reset=false) {
    if(root.nodeType===3){textNode(root,reset);return}
    if(root.nodeType!==1 && root.nodeType!==9)return;
    if(root.nodeType===1 && ['SCRIPT','STYLE','TEXTAREA'].includes(root.tagName))return;
    const walk=document.createTreeWalker(root,NodeFilter.SHOW_TEXT);while(walk.nextNode())textNode(walk.currentNode,reset);
    const elements=root.nodeType===1?[root,...root.querySelectorAll('[placeholder],[aria-label]')]:root.querySelectorAll('[placeholder],[aria-label]');
    for(const element of elements)for(const attr of ['placeholder','aria-label']){
      if(!element.hasAttribute(attr))continue;
      const key='i18n'+attr.replace(/-([a-z])/g,(_,x)=>x.toUpperCase());
      if(!element.dataset[key])element.dataset[key]=element.getAttribute(attr);
      const original=element.dataset[key], value=attrs[original];
      element.setAttribute(attr,lang==='ru'||!value?original:value[lang==='en'?0:1]);
    }
  }
  const selector=document.createElement('select');selector.setAttribute('aria-label','Language / 语言 / Язык');
  selector.innerHTML='<option value="ru">Русский</option><option value="en">English</option><option value="zh">中文</option>';
  selector.value=lang;selector.className='language-picker';
  document.querySelector('header').insertBefore(selector,document.getElementById('connection'));
  const observer=new MutationObserver(records=>{for(const r of records){if(r.type==='characterData')textNode(r.target);else for(const node of r.addedNodes)subtree(node)}});
  observer.observe(document.body,{subtree:true,childList:true,characterData:true});
  selector.addEventListener('change',()=>{lang=selector.value;document.documentElement.lang=lang==='zh'?'zh-CN':lang;try{localStorage.setItem('ecg-language',lang)}catch(_){}subtree(document.body,true)});
  document.documentElement.lang=lang==='zh'?'zh-CN':lang;subtree(document.body,true);
  const oldAlert=window.alert.bind(window),oldConfirm=window.confirm.bind(window);
  window.alert=message=>oldAlert(translate(String(message)));window.confirm=message=>oldConfirm(translate(String(message)));
})();

</script></body></html>)PAGE";
