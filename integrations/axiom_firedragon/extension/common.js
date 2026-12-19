'use strict';
const Ident = /^[1-9A-HJ-NP-Za-km-z]{32,44}$/;
const alphabet='123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz';
function key32(value) {
  if(typeof value !== 'string'||!Ident.test(value)) return false;
  let n=0n;
  for(const char of value) n=n*58n+BigInt(alphabet.indexOf(char));
  const leading=/^1*/.exec(value)[0].length;
  return leading+(n===0n?0:Math.ceil(n.toString(16).length/2))===32;
}
const AuthCode = /^[a-f0-9]{64}$/;
const Session = /^[a-f0-9]{32}$/;
function pairOf(href) {
  try {
    const url = new URL(href);
    if (url.origin !== 'https://axiom.trade') return null;
    const match = /^\/(?:t|token)\/([^/]+)\/?$/.exec(url.pathname);
    if (!match || !key32(match[1])) return null;
    const chain = url.searchParams.getAll('chain');
    if (chain.length > 1 || (chain.length && !['sol', 'solana'].includes(chain[0]))) return null;
    return match[1]; // Pair route ID, NOT necessarily a mint.
  } catch { return null; }
}
const safeInt = n => Number.isSafeInteger(n) && n >= 0;
const isFresh = (ms, maxAge = 15000, now = Date.now()) => safeInt(ms) && now >= ms && now - ms <= maxAge;
