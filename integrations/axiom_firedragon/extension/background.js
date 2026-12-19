'use strict';
const api = globalThis.browser || globalThis.chrome;
const target = 'http://127.0.0.1:17651/journal/v1';
const db = new Promise((resolve, reject) => {
  const request = indexedDB.open('meme-axiom-journal-v1', 1);
  request.onupgradeneeded = () => {
    const database = request.result;
    database.createObjectStore('meta');
    const journal=database.createObjectStore('journal', {autoIncrement:true});
    journal.createIndex('pair', 'pair');
    journal.createIndex('event', 'event',{unique:true});
  };
  request.onsuccess = () => resolve(request.result);
  request.onerror = () => reject(new Error('Локальное хранилище недоступно'));
});
async function op(names, mode, action) {
  const database = await db;
  return new Promise((resolve,reject) => {
    const tx = database.transaction(names, mode);
    let response;
    const set = value => { response = value; };
    tx.oncomplete = () => resolve(response);
    tx.onabort = tx.onerror = () => reject(new Error('Запись локального журнала не завершена'));
    action(tx,set);
  });
}
const key = pair => 'binding:' + pair;
const getBinding = pair => op(['meta'],'readonly',(tx,set) => {
  const req = tx.objectStore('meta').get(key(pair));
  req.onsuccess = () => set(req.result);
});
const saveBinding = (pair,binding) => op(['meta'],'readwrite',tx => {
  if (binding) tx.objectStore('meta').put(binding,key(pair));
  else tx.objectStore('meta').delete(key(pair));
});
const readManual = (pair,after=0,limit=500,mintFilter=null) => op(['journal'],'readonly',(tx,set) => {
  const req = tx.objectStore('journal').index('pair').openCursor(IDBKeyRange.only(pair),mintFilter?'prev':'next');
  const results = [];
  req.onsuccess = () => {
    const c = req.result;
    if (!c || results.length === limit) return set(results);
    if (c.primaryKey > after && (!mintFilter || (c.value.type === 'manual' && c.value.mint === mintFilter))) {
      results.push({id:c.primaryKey,...c.value});
    }
    c.continue();
  };
});
async function update(pair,binding) {
  if (!binding?.token) return { text:'Модель не подключена' };
  const url = new URL(target);
  url.searchParams.set('cursor', String(binding.cursor));
  if (binding.session) url.searchParams.set('session',binding.session);
  let body;
  try {
    const res = await fetch(url.href, {headers:{Authorization:'Bearer '+binding.token},credentials:'omit',
      cache:'no-store', redirect:'error', signal:AbortSignal.timeout(2500)});
    if (!res.ok) return {text: 'Локальный журнал недоступен (' + res.status + ')'};
    body = await res.json();
  } catch { return {text:'Локальный мост не отвечает'}; }
  if (body?.version !== 1 || body.mint !== binding.mint || !Session.test(body.session) ||
      (binding.session && binding.session !== body.session) || !Array.isArray(body.rows) ||
      body.rows.length > 32 || !safeInt(body.cursor) || body.cursor < binding.cursor)
    return {text:'Mint или формат журнала не совпал; модель не показана'};
  let lastSeq = binding.cursor, last = binding.last ?? null;
  const labels = {
    SIGNAL: 'сигнал на вход', BUY: 'демопокупка исполнена', SELL: 'демопродажа исполнена',
    EXIT_REQUEST: 'запрос на выход (ещё не продажа)', UNKNOWN: 'цена выхода неизвестна',
    CANCEL: 'демовход отменён', HOLD: 'удержание', WAIT: 'нет входа'
  };
  const expectedClass = {SIGNAL:'decision',BUY:'paper_fill',SELL:'paper_fill',
    EXIT_REQUEST:'request',UNKNOWN:'outcome_unknown',CANCEL:'cancelled',HOLD:'decision',WAIT:'decision'};
  const rows = [];
  for (const row of body.rows) {
    if (!row || !safeInt(row.sequence) || row.sequence <= lastSeq || row.sequence > body.cursor ||
        !safeInt(row.t) || !safeInt(row.recorded_ms) || ![20,100].includes(row.profile) ||
        !Array.isArray(row.events) || row.events.length > 8 || !Array.isArray(row.trades) ||
        row.trades.length > 2000 || !['admitted','no_proven_quote'].includes(row.market_status))
      return {text:'Неполная запись журнала; курсор не изменён'};
    for (const e of row.events) {
      if (!e || !Object.hasOwn(expectedClass,e.kind) || expectedClass[e.kind]!==e.class_ ||
          e.t!==row.t || e.source!=='meme:paper_model' ||
          (['SIGNAL','BUY','SELL','WAIT'].includes(e.kind) && row.market_status!=='admitted'))
        return {text:'Неверное событие журнала; курсор не изменён'};
    }
    lastSeq = row.sequence;
    const eventLabels=row.events.map(e=>labels[e.kind]);
    last = {t:row.t, ms:row.recorded_ms, profile:row.profile,
      eventLabels, marketStatus:row.market_status};
    rows.push({type:'model_tick',pair,mint:binding.mint,session:body.session,sequence:row.sequence,t:row.t,
      recorded_ms:row.recorded_ms,profile:row.profile,events:row.events,
      trades:row.trades,curve_clock:row.curve_clock,market_status:row.market_status,
      event:pair+':'+body.session+':'+row.sequence});
  }
  if (body.cursor !== binding.cursor || binding.session !== body.session) {
    await op(['meta','journal'],'readwrite',tx => {
      const journal = tx.objectStore('journal');
      for (const row of rows) {
        const existing=journal.index('event').getKey(row.event);
        existing.onsuccess=()=>{if(existing.result===undefined) journal.add(row);};
      }
      tx.objectStore('meta').put({...binding,cursor:body.cursor,session:body.session,last},key(pair));
    });
  }
  if (body.more) return {text:'Дочитываю историю журнала'};
  if (!last || !isFresh(last.ms) || !isFresh(last.t * 1000, 20000))
    return {text:'Данных сейчас нет или они устарели'};
  if (!last.eventLabels?.length) return {text:last.marketStatus==='admitted' ?
    'Pump.fun · новых событий решения нет' : 'Нет подтверждённой котировки для модели'};
  const stamp=new Date(last.t*1000).toLocaleTimeString('ru-RU',{hour12:false});
  return {text:'Pump.fun · ' + last.eventLabels.join(' · ') + ' · ' + stamp + ' · $' + last.profile, ts:last.ms};
}
let jobs=Promise.resolve();
function enqueue(fn) {
  const run = jobs.then(fn);
  jobs = run.catch(() => {});
  return run;
}
function uiSender(sender) {
  return typeof sender.url === 'string' && sender.url === api.runtime.getURL('popup.html');
}
async function fromPopup(m) {
  const [tab] = await api.tabs.query({active:true,currentWindow:true});
  const pair = pairOf(tab?.url);
  if (!pair || pair !== m.pair && m.op !== 'context')
    return {ok:false,error:'Нужна открытая вкладка пары Axiom'};
  const binding = await getBinding(pair);
  switch (m.op) {
  case 'context': return {ok:true,pair,mint:binding?.mint??'',manual:binding?.mint?await readManual(pair,0,10,binding.mint):[]};
  case 'bind':
    if (!key32(m.mint) || !m.verified ||
        (m.token !== '' && (typeof m.token !== 'string' || !AuthCode.test(m.token)))) throw new Error('Проверь mint, подтверждение и код сессии');
    if (binding?.mint && binding.mint !== m.mint) throw new Error('Сначала отвяжи прежний mint');
    if (binding?.token === m.token && binding?.mint === m.mint) break;
    await saveBinding(pair,{mint:m.mint,token:m.token,cursor:0,session:null,last:null});
    break;
  case 'unlink': await saveBinding(pair,null); break; // intentionally keeps historical records
  case 'manual': {
    if (!binding || !['BUY','SELL'].includes(m.side) || !['demo','observed'].includes(m.mode) ||
        typeof m.note !== 'string' || m.note.length > 500) throw new Error('Проверь тип сделки и заметку');
    const decimal = value => typeof value === 'string' && /^(?:\d{1,12})(?:\.\d{1,18})?$/.test(value) && Number(value) > 0;
    if (!(m.price === '' || decimal(m.price)) || !(m.amount === '' || decimal(m.amount))) throw new Error('Цена и количество: положительные числа или пусто');
    await op(['journal'],'readwrite',tx=>tx.objectStore('journal').add({type:'manual',pair,mint:binding.mint,
      side:m.side,mode:m.mode,price_sol_token:m.price||null,amount_tokens:m.amount||null,note:m.note,recorded_ms:Date.now()}));
    break;
  }
  case 'export':
    if (!safeInt(m.after)) throw new Error('Недопустимый курсор вида');
    return {ok:true, rows:await readManual(pair,m.after,500)};
  default: throw new Error('Неизвестный запрос');
  }
  return {ok:true};
}
api.runtime.onMessage.addListener((m,sender,sendResponse) => {
  if (!m || typeof m !== 'object' || sender.id !== api.runtime.id) return;
  let task;
  if (m.op === 'overlay' && sender.frameId === 0 && pairOf(sender.url) && key32(m.pair)) {
    task = enqueue(async () => {
      // Verify the tab still points at this exact pair, even during SPA navigation.
      const tab = await api.tabs.get(sender.tab.id);
      if (!tab.active || pairOf(tab.url) !== m.pair) return {text:'Эта пара не активна'};
      return update(m.pair,await getBinding(m.pair));
    });
  } else if (uiSender(sender)) {
    task = enqueue(() => fromPopup(m));
  } else return;
  task.then(sendResponse,error => sendResponse({ok:false,error:String(error.message||error)}));
  return true;
});
