'use strict';
const extension = globalThis.browser || globalThis.chrome;
const $ = id => document.getElementById(id);
let pair = null;
const send = (op,fields={}) => extension.runtime.sendMessage({op,pair,...fields}).then(r => {
  if (!r?.ok) throw new Error(r?.error || 'Нет ответа от расширения');
  return r;
});
const status = message => { $('status').textContent = message; };
async function load(initial=false) {
  const r = await send('context');
  if (pair && pair !== r.pair) throw new Error('Axiom переключил пару. Открой панель заново.');
  pair = r.pair;
  $('pair').textContent = pair;
  $('bound').textContent = r.mint || 'Не привязан';
  if(initial) $('mint').value = r.mint;
  $('settings').open = !r.mint;
  $('manual').querySelector('button').disabled = !r.mint;
  $('latest').replaceChildren();
  for (const row of r.manual) {
    const li = document.createElement('li');
    li.textContent = [new Date(row.recorded_ms).toLocaleString(),row.side,
      row.mode === 'demo' ? 'демо':'наблюдение', row.price_sol_token ? row.price_sol_token+' SOL/токен':null,
      row.amount_tokens ? row.amount_tokens+' токенов':null,'mint '+row.mint,row.note].filter(Boolean).join(' · ');
    $('latest').append(li);
  }
  if (!r.manual.length) $('latest').textContent = 'Нет записей';
  $('panel').hidden = false;
}
$('bind').onsubmit = async e => {
  e.preventDefault();
  try {
    await send('bind',{mint:$('mint').value.trim(),verified:$('verified').checked,token:$('token').value.trim()});
    $('token').value = '';
    await load();
    status('Привязано. Локальный мост проверяется только на активной паре.');
  } catch (e) {status(e.message);}
};
$('unlink').onclick = async () => {
  try {await send('unlink'); $('mint').value=''; $('verified').checked=false; await load();
    status('Отвязано. История сохранена.');
  } catch(e) {status(e.message);}
};
$('manual').onsubmit = async e => {
  e.preventDefault();
  try {
    await send('manual',{side:$('side').value,mode:$('mode').value,price:$('price').value.trim().replace(',','.'),
      amount:$('amount').value.trim().replace(',','.'),note:$('note').value});
    $('manual').reset();await load();status('Записано локально. Ордер не отправлялся.');
  } catch(e) {status(e.message);}
};
$('backup').onclick = async () => {
  const btn=$('backup'); btn.disabled=true;
  try {
    const bits = [];
    let after=0, count=0;
    while(true) {
      const {rows}=await send('export',{after});
      for (const row of rows) bits.push(JSON.stringify(row)+'\n');
      count+=rows.length;
      if(rows.length<500) break;
      after=rows.at(-1).id;
      if(count>=100000) throw new Error('Журнал больше 100 000 строк; исходный JSONL моста сохранён отдельно. Удаления не было.');
    }
    const url=URL.createObjectURL(new Blob(bits,{type:'application/x-ndjson'}));
    const a=document.createElement('a');a.href=url;a.download='meme-axiom-'+pair+'.jsonl'; a.click();
    setTimeout(()=>URL.revokeObjectURL(url),2000);
    status('Экспорт: '+count+' записей. Сохрани файл отдельно от FireDragon.');
  } catch(e) {status(e.message);}
  finally{btn.disabled=false;}
};
load(true).then(()=>status('Локально · без ордеров'), e=>status(e.message));
