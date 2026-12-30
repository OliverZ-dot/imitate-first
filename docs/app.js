'use strict';
const $ = id => document.getElementById(id);
const {scores, curves, episodes, distances, cube} = window.STUDY;
let zh = location.hash === '#zh';
const t = (en, cn) => zh ? cn : en;
const fmt = x => x.toLocaleString('en-US');
const percent = a => (100 * a.hits / a.n).toFixed(1) + '%';
const tr = [...document.querySelectorAll('[data-zh]')];
tr.forEach(el => el.dataset.en = el.textContent);
let clock, round = '9', budget = '3', lift = '0';
const scene = () => episodes[$('scene').value];
const range = $('timeline');
const shape = 'M-60 0H60V30H15V120H-15V30H-60Z';
const transform = s => `translate(${s[2]} ${s[3]}) rotate(${s[4] * 180 / Math.PI})`;
const xy = s => `cx="${s[0]}" cy="${s[1]}"`;

function boards() {
  const frame = Number(range.value);
  const {start, goal} = scene();
  for (const id of ['base','ours']) {
    const path = scene()[id];
    const k = Math.min(frame,path.length);
    const p = k === 0 ? start : path[k-1];
    const points = [start,...path.slice(0,k)].map(s => s.slice(0,2).join(',')).join(' ');
    $(id).innerHTML = `<path d="${shape}" transform="${transform(goal)}" fill="#c3e7d9"/>
      <polyline points="${points}" fill="none" stroke="currentColor" opacity=".72" stroke-width="3.8" stroke-linecap="round" stroke-linejoin="round"/>
      <circle ${xy(start)} r="5" fill="white" stroke="currentColor" stroke-width="2"/>
      <path d="${shape}" transform="${transform(p)}" fill="currentColor"/>
      <g fill="none" stroke="#006759" stroke-width="3.2">
        <path d="${shape}" transform="${transform(goal)}" stroke-dasharray="7 5"/>
        <circle ${xy(goal)} r="19"/>
      </g>
      <circle ${xy(p)} r="15" fill="#ffbf44" stroke="#152f32" stroke-width="2.8"/>`;
    const label = k === path.length ? id === 'base' ? t('Miss','未命中') : t('Hit','命中') : t('Step','步数');
    $(id+'-status').textContent = `${label} · ${k}`;
  }
  $('step').value = `${frame} / ${range.max}`;
  updatePlay();
}
function updatePlay() {
  const end = range.value === range.max;
  const label = clock ? t('Pause','暂停') : end ? t('Replay','重播') : t('Play','播放');
  $('play').setAttribute('aria-label', label);
  $('play').title = label;
  $('play').firstElementChild.innerHTML = clock ? '<path d="M4 3h4v14H4zM12 3h4v14h-4z"/>' :
    end ? '<path d="M3 9a7 7 0 1 1 1 6" fill="none" stroke="currentColor" stroke-width="2.1"/><path d="M.5 4v7h7z"/>' :
    '<path d="M5 2l12 8-12 8z"/>';
}
function stop() { clearInterval(clock); clock = null; updatePlay(); }
$('play').onclick = () => {
  if (clock) return stop();
  if (range.value === range.max) range.value = 0;
  clock = setInterval(() => {
    range.value = Number(range.value)+1;
    if (range.value === range.max) stop();
    boards();
  },78);
  boards();
};
range.oninput = () => { stop(); boards(); };
document.addEventListener('visibilitychange', () => { if(document.hidden) stop(); });
function episode(reset=false) {
  const key = $('scene').value;
  const info = scene();
  if(reset) { stop(); range.max = info.base.length; range.value = range.max; }
  const labels = {
    online: t('Same round-nine weights, three CEM iterations per solve.','两组使用相同的第九轮权重，每次搜索迭代 3 次。'),
    short: t('25-command goal gap, three iterations. Search begins immediately.','目标间隔 25 条指令，直接搜索，每次迭代 3 次。'),
    exclude: t('Excluded from prior fitting and online collection, 30 iterations per solve.','该回合未参与先验拟合和在线采集，每次搜索迭代 30 次。'),
    far: t('75-command gap, three iterations. The deferred policy uses the offline prior.','目标间隔 75 条指令，每次搜索迭代 3 次。推迟搜索的一组使用离线先验。'),
    mixed: t('Three random commands precede the decision. The selector chooses deferral with the offline prior.','先执行 3 条随机指令，选择器随后选用离线先验并推迟搜索。')
  };
  $('base-label').textContent = key === 'short' ? 'CEM' : t('Continuous','连续搜索');
  $('ours-label').textContent = key === 'short' ? t('Projected CEM','投影 CEM') : key === 'mixed' ? t('Adaptive','自动选择') : t('Deferred + projection','推迟搜索 + 投影');
  $('source').textContent = `${t('Seed','种子')} ${info.seed} · ${t('Trial','序号')} ${info.index}`;
  $('sceneNote').textContent = labels[key] + t(` Selected recovery from row ${fmt(info.row)}. Both panels use recorded simulator states. The successful branch stops at its first hit. Trial indices start at zero.`,
    ` 选自数据第 ${fmt(info.row)} 行的改善案例。两侧使用保存的仿真状态，首次命中即停止。序号从 0 开始。`);
  boards();
}
$('scene').onchange = () => episode(true);
function results() {
  const rows = scores[round+'-'+budget];
  const [base, , ours] = rows;
  $('rate').textContent = percent(ours);
  $('gain').textContent = '+' + ((ours.hits-base.hits)*100/base.n).toFixed(1) + t(' pp',' 个百分点');
  $('saved').textContent = (100*(1-ours.work/base.work)).toFixed(1)+'%';
  $('work').textContent = `${fmt(base.work)} → ${fmt(ours.work)}`;
  const metric = (pct,label) => `<div class="metric" role="cell"><i><u style="width:${pct}%"></u></i><b>${label}</b></div>`;
  const names = [t('Continuous','连续搜索'),t('Deferred','推迟搜索'),t('Deferred + projection','推迟搜索 + 投影')];
  $('rows').innerHTML = rows.map((row,i) => `<div class="line" role="row"><span role="cell">${names[i]}</span>
    ${metric(100*row.hits/row.n,percent(row))}${metric(100*row.work/base.work,fmt(row.work))}</div>`).join('');
  $('pairNote').textContent = t(`Of the same 500 starts, the combined method recovered ${ours.gains} misses and lost ${ours.losses} successes.`,
    `同样的 500 个起点中，组合方法挽回了 ${ours.gains} 次失败，损失了 ${ours.losses} 次原有成功。`);
}
function curve() {
  const k = Number($('cursor').value);
  $('time').value = k;
  const x = n => 45 + 3.77*n, y = n => 173 - 1.94*n;
  let svg = '';
  for (const tick of [0,25,50,75]) {
    svg += `<path d="M45 ${y(tick)}H422" stroke="#d5ded8"/><text x="36" y="${y(tick)+5}" text-anchor="end">${tick}%</text>`;
  }
  for(const tick of [0,25,50,75,100]) svg += `<text x="${x(tick)}" y="194" text-anchor="middle">${tick}</text>`;
  svg += `<path d="M${x(25)} 14V173" stroke="#647e7e" stroke-dasharray="4 4"/><text x="${x(25)+6}" y="30">${t('Handoff','交接')}</text>
    <path d="M${x(k)} 14V173" stroke="#567577"/>`;
  for(const [key,color] of [['swap','#ba4b24'],['direct','#006d5d']]) {
    const a = curves[key];
    const path = 'M45 173'+a.map((v,i) => `H${x(i)}V${y(v)}`).join('');
    svg += `<path d="${path}" stroke="${color}" fill="none" stroke-width="2.7"/><circle cx="${x(k)}" cy="${y(a[k])}" r="5" fill="${color}" stroke="white" stroke-width="2"/>`;
    $(key === 'swap' ? 'early' : 'direct').textContent = a[k].toFixed(1)+'%';
  }
  $('curve').innerHTML = svg;
}
$('cursor').oninput = curve;
function scrub(e) {
  const box = $('curve').getBoundingClientRect();
  $('cursor').value = Math.round(((e.clientX-box.left)/box.width*440-45)/3.77);
  curve();
}
$('curve').onpointermove = scrub;
$('curve').onpointerdown = scrub;
function gallery() {
  const names = [t('Start','起点'),t('Goal','目标'),'CEM',t('Projected CEM','投影 CEM')];
  const [a,b] = cube;
  $('cubeNote').textContent = t(`At 30 iterations, projection raised success from ${percent(a)} to ${percent(b)}. It recovered ${b.gains} misses without losing a success across ${a.n} trials.`,
    `150 次试验中，每次搜索迭代 30 次。投影将成功率从 ${percent(a)} 提升至 ${percent(b)}，挽回 ${b.gains} 次失败，保留了所有原有成功。`);
  $('poses').innerHTML = names.map((name,i) => {
    const dist = i>1 ? ' · '+distances[lift][i-2].toFixed(1)+' cm' : '';
    return `<figure class="${['','','base','ours'][i]}"><img width="448" height="448" src="assets/cube-${lift}-${i}.png" alt="${name}" loading="lazy"><figcaption>${name}${dist}</figcaption></figure>`;
  }).join('');
}
for (const id of ['budget','round','cube']) {
  const buttons = [...$(id).querySelectorAll('button')];
  for (const button of buttons) {
    button.setAttribute('aria-pressed',button.getAttribute('aria-pressed') || 'false');
    button.onclick = () => {
      buttons.forEach(el => el.setAttribute('aria-pressed',String(el === button)));
      if (id === 'budget') budget=button.value;
      if (id === 'round') round=button.value;
      if (id === 'cube') lift=button.value;
      if (id === 'cube') gallery(); else results();
    };
  }
}
function render(first) {
  document.documentElement.lang = zh ? 'zh-Hans' : 'en';
  $('lang').textContent = t('中文','EN');
  $('lang').lang = t('zh-Hans','en');
  tr.forEach(el => el.textContent = zh ? el.dataset.zh : el.dataset.en);
  $('scene').setAttribute('aria-label', t('PushT example','PushT 案例'));
  $('timeline').setAttribute('aria-label',t('Command number','指令序号'));
  episode(first); results(); curve(); gallery();
}
$('lang').onclick = () => { zh=!zh; render(false); };
render(true);
