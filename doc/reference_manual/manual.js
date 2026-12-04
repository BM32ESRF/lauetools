{
const toc=document.getElementById('toc'),q=document.getElementById('q'),res=document.getElementById('res'),ol=toc.querySelector('ol'),menu=document.getElementById('menu');
menu.onclick=()=>{const o=toc.classList.toggle('open');menu.setAttribute('aria-expanded',o)};
const links=[...ol.querySelectorAll('a')],map=new Map(links.map(a=>[a.getAttribute('href').slice(1),a]));
const heads=[...document.querySelectorAll('main h2[id],main h3[id]')];
function mark(){let c=heads[0];for(const h of heads){if(h.getBoundingClientRect().top<90)c=h;else break}
const top=c.id.split('-')[0];links.forEach(a=>a.classList.remove('on'));const a=map.get(c.id);if(a){a.classList.add('on')}
ol.querySelectorAll('.l2').forEach(li=>li.classList.toggle('show',li.firstChild.getAttribute('href').startsWith('#'+top+'-')))}
let t;addEventListener('scroll',()=>{clearTimeout(t);t=setTimeout(mark,80)},{passive:true});mark();
links.forEach(a=>a.addEventListener('click',()=>{if(innerWidth<900){toc.classList.remove('open')}}));
const items=[...document.querySelectorAll('main h2[id],main h3[id],main h4[id],main td code')];
q.oninput=()=>{const s=q.value.trim().toLowerCase();if(s.length<2){res.hidden=true;ol.hidden=false;return}
toc.classList.add('open');ol.hidden=true;res.hidden=false;res.textContent='';let n=0;
for(const e of items){if(!e.textContent.toLowerCase().includes(s))continue;if(++n>60)break;const a=document.createElement('a');a.href='#';a.textContent=e.textContent;
a.onclick=ev=>{ev.preventDefault();if(innerWidth<900)toc.classList.remove('open');e.scrollIntoView({block:'center'})};res.append(a)}
if(!n)res.textContent='Nothing found.'};

const pb=document.getElementById('pdf'),pm=document.getElementById('pdfmsg');
if(window.claude&&claude.use)claude.use('downloads').then(d=>{if(!d)return;pb.hidden=false;pb.onclick=async()=>{pm.textContent='Preparing the file';
try{const r=await fetch('LaueTools_ReferenceManual.pdf');if(!r.ok)throw 0;const b=await r.blob();await d.save({filename:'LaueTools_ReferenceManual.pdf',data:b});pm.textContent=''}
catch(e){pm.textContent='The PDF was not saved.'}}}).catch(()=>{});
}
