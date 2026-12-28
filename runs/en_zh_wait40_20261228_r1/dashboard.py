"""Standalone paired wait and quality dashboard."""
import json,sys
from pathlib import Path
d=Path(sys.argv[1])
read=lambda name:json.loads((d/name).read_bytes())
wait=read('wait.json'); metrics=read('all.json')
arms=list(wait)
names=['Legacy baseline','Defer only','V1','V2','V3','Fixed@V1','Fixed@V2','Fixed@V3']
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>活动检测下的空轮等待上限</title><style>
*{box-sizing:border-box}body{margin:0;background:#f0f5f5;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif;color:#163743}
main{max-width:940px;margin:32px auto;padding:0 15px 60px}header{color:#176963;letter-spacing:.1em;font-size:14px;font-weight:700}
h1{font-size:clamp(23px,4vw,32px);margin:10px 0}h2{font-size:20px;margin:0}p{margin:6px 0 14px}small{display:block;color:#47616c}section{margin:16px 0;padding:20px 24px;border-radius:16px;background:white}
.row{display:grid;align-items:center;grid-template-columns:122px 1fr 100px;gap:8px;margin:18px 0}
.bar{height:11px;background:#aebfc9;border-radius:1px 4px 4px 1px;min-width:1px}.now{background:#08796e;margin-top:4px}
.label{display:inline-block;border-radius:4px;padding:2px 8px;margin:6px 5px 0 0;background:#dce5e9;color:#284859}.num{text-align:right;font-weight:700}
button{background:white;border:1px solid #c8d5da;border-radius:8px;color:inherit;padding:6px 10px;margin:6px 4px 4px 0;font:inherit;cursor:pointer}button[aria-pressed=true]{background:#1f4856;color:white}
.pair{padding:10px 0;display:flex;flex-wrap:wrap;justify-content:space-between;gap:6px;border-bottom:1px solid #edf1f3}.pair small{flex:0 0 100%;text-align:right}.down{color:#af421e}.up{color:#00776b}
@media(max-width:560px){.row{grid-template-columns:104px 1fr 75px;font-size:14px}section{padding:16px 13px}main{margin:20px auto}}
</style><main><header>EN → ZH　 /　 40 TALKS</header><h1>活动语音中的连续空输出，缩短到最多两轮</h1>
<p>比较旧策略与“连续两轮无有效文字后，再考虑一次首步 EOS”。只有最近 96 帧至少 8 帧活跃，且首步 EOS 概率不高于 0.95 时，才尝试候选词。</p>
<section><h2>最长连续无有效文字轮数</h2><span class="label">修改前</span><span class="label" style="background:#d4f4e9;color:#006754">等待上限</span>
<div id="waitKeys"></div><div id="chart"></div><small>有效文字按包含汉字、字母或数字计算。两轮即 1.92 秒没有新词。圆点和回合数反映不同范围，观察趋势使用条长。</small></section>
<section><h2>翻译质量和计算延迟</h2><div id="metricKeys"></div><div id="numbers"></div><small>每组均与它在上次未加等待上限时的结果配对比较。95% 区间按 talk 重采样 2,000 次，没有做多重比较校正。</small></section>
<section><h2>注意</h2><p>V1 的 BLEU 与 chrF 相对上次下降，95% 区间不含零。V2、V3 的 BLEU、chrF 和 XCOMET-XL 区间都跨零。本轮解决了活动语音上的长时间无输出，但未保证纠错或减少重复译文。</p><p>代码在稳定性阈值触发时只检查首步 EOS，不改变后续安全截断器。无活动语音时允许继续等待。数值来自开发集。</p></section></main>
<script>const waitData=WAIT_DATA,results=METRICS,arms=ARMS,names=NAME_DATA;
const $=id=>document.getElementById(id);
const waitKeys={longest_lexical_run:'最长连续无有效文字轮数',lexical_stalls_3:'发生三轮以上连续空输出的样本数',worst_inter_emission_ms:'最大两次文字输出间隔（毫秒）',peak:'最大单次音频重送（帧）'};
const metricKeys={BLEU:['BLEU',2],chrF:['chrF',2],XL:['XCOMET-XL',2],CA_LAAL:['CA-LAAL（毫秒）',0],RTF:['RTF',3]};
function addButtons(id,values,handler,initial){let node=$(id);node.innerHTML='';for(const [key,value] of Object.entries(values)){const b=document.createElement('button');b.textContent=value;let run=()=>{node.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));handler(key)};b.onclick=run;node.appendChild(b);if(key===initial)run()}}
function displayWait(key){let size=Math.max(1,...arms.flatMap(a=>[waitData[a].before[key],waitData[a].after[key]]));$('chart').innerHTML=arms.map((a,i)=>'<div class="row"><b>'+names[i]+'</b><div><div class="bar" style="width:'+100*waitData[a].before[key]/size+'%"></div><div class="bar now" style="width:'+100*waitData[a].after[key]/size+'%"></div></div><span class="num">'+waitData[a].before[key]+' → '+waitData[a].after[key]+'</span></div>').join('')}
function displayMetric(key){let nd=metricKeys[key][1];$('numbers').innerHTML=arms.slice(1).map((a,i)=>{let before=results.arms['prev_'+a][key],after=results.arms[a][key],p=results.paired[a+' - prev_'+a][key],delta=after-before;return '<div class="pair"><b>'+names[i+1]+'</b><span>'+before.toFixed(nd)+' → '+after.toFixed(nd)+'　<b class="'+(delta>0?'up':'down')+'">'+(delta>0?'+':'')+delta.toFixed(nd)+'</b></span><small>95% 区间 ['+p.ci95.map(x=>(x>0?'+':'')+x.toFixed(nd)).join(', ')+']</small></div>'}).join('')}
addButtons('waitKeys',waitKeys,displayWait,'longest_lexical_run');addButtons('metricKeys',metricKeys,displayMetric,'XL');
</script></html>"""
html=html.replace('WAIT_DATA',json.dumps(wait,separators=(',',':'),ensure_ascii=False))
html=html.replace('METRICS',json.dumps(metrics,separators=(',',':'),ensure_ascii=False))
html=html.replace('ARMS',json.dumps(arms,separators=(',',':'),ensure_ascii=False))
html=html.replace('NAME_DATA',json.dumps(names,separators=(',',':'),ensure_ascii=False))
(d/'comparison.html').write_text(html)
