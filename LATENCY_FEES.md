# Проверка фактических комиссий и публичного фида PumpSwap

Только чтение. Нужны Python 3 и `websockets>=14` для замера WS (для режима только истории сторонние пакеты не нужны). Если проект поставил зависимости в `.venv`, замени `python3` на `.venv/bin/python`. На своём компьютере:

```bash
cd ~/meme
git pull --ff-only
python3 -B latency_fee_probe.py \
  --mint F9pY3YEQAkZwqPf7rymEgE9RWXcwtseQuBcc8Fwmpump \
  --pool 9Gc6Dz6e6RZuheErc3CjW3gRbpUbyjZ5tfdaMrxgXzDG \
  --history 64 --live 180 --sol-usd 100
```

`--rpc` по умолчанию `https://solana-rpc.publicnode.com`; `--ws` — `wss://api.mainnet-beta.solana.com`. Альтернативно можно задать `SOLANA_HTTP` / `SOLANA_WS`. Указанные аккаунты проходят on-chain проверку: поддерживается только выбранный mint/WSOL, где WSOL — валюта котировки. Для чистого замера WS используй `--history 0`, для истории без WS — `--live 0`. Для сравнения каналов запусти отдельно с `--ws wss://solana-rpc.publicnode.com` и не объединяй окна. `--sol-usd 100` — условный курс для примера на $2, не котировка.

Для проверки конкретной публичной продажи тем же декодером (без просмотра следующих транзакций):

```bash
python3 -B latency_fee_probe.py \
  --mint F9pY3YEQAkZwqPf7rymEgE9RWXcwtseQuBcc8Fwmpump \
  --pool 9Gc6Dz6e6RZuheErc3CjW3gRbpUbyjZ5tfdaMrxgXzDG \
  --history 0 --signature edmUUCzY956sU2WUx6yPGSWuzh3Pw6AQQu9hfGtQY9VvcMXroQ94QTY5caazeYBDxqqZV2ZnUe87N6VtVmC2wxV
```

## Что удалось измерить 19 декабря 2026 (UTC)

- **На выбранном пуле** окно WS 02:40:58–02:44:19: обе подписки приняты, уведомлений не было. Его локальную задержку в этом окне измерить нельзя. В доступной истории интервал между соседними проверенными транзакциями p50 5 с, p90 111 с (36 интервалов, неполное покрытие). Это частота сделок, не скорость RPC и не свежесть исполнимой котировки.
- **Отдельный активный SI/SOL контроль**, pool `wUXk82ooVHrYmF37f48iXVX8WpKkkMuGHL8F1LmNums`, mint `6RmDL8XbpvLvG8sraFDD4ugnRNPVkbyUtW5QNN5ipump`: PublicNode, 02:41:53–02:43:03. Из 159 processed / 161 confirmed уведомлений, по 5 ошибок в каждом потоке, 154 совпавшие пары. Разница поступления `confirmed − processed`: p50 182 мс, p90 293 мс, диапазон −56…565 мс. Иногда порядок уведомлений обратный. На публичном Solana WS — n=63, p50 138 / p90 262 мс (58…342 мс); он оборвал соединение через ~35 с с ошибкой протокола, в том числе были 65 processed-дублей. Это наблюдение из одного облачного клиента, не сервисный SLA и не задержка заявки. Независимая разница локальных UTC-часов и оценочного секундного `blockTime` по 22 confirmed сообщениям у PublicNode: грубо p50 1.0 / p90 1.4 с; время блока неточное, смещение часов не исключено.
- **Комиссии выбранного пула**: из 64 публичных подписей fetched 52 транзакции, 12 таймаутов. Из 52: 37 verified swap transactions (35 fee breakdown первоначальным строгим разбором; позже по доступным записям проверены варианты BuyExactQuoteIn, итог этой выборки не пересчитан), 11 failed ссылались на пул (4 вызвали PumpSwap), 4 не содержали проверенного события. У подтверждённых swap tx `meta.fee` p50 28 952 / p90 154 600 лампортов, диапазон 5 000…1 005 000. Проверенная составляющая priority p50 19 999 / p90 149 600 входит в эту сумму. Отдельно в 1/37 виден перевод на Jito 200 000 лампортов. Наблюдавшееся финансирование создаваемых счетов отдельно, 27/37: среди положительных p50 754 475 / p90 1 521 825 лампортов, не считать это net rent.
- В 35 разложенных событиях (32 продаж, 3 покупки) ставка 125 bps за сторону: LP 2, protocol 93, creator field 30. Пример [проверенной продажи](https://solscan.io/tx/edmUUCzY956sU2WUx6yPGSWuzh3Pw6AQQu9hfGtQY9VvcMXroQ94QTY5caazeYBDxqqZV2ZnUe87N6VtVmC2wxV): 931 + 43 250 + 13 952 = 58 133 лампорта внутри свапа и 13 141 отдельно в `meta.fee`. При условном $100/SOL на одинаковых $2 на обеих сторонах 1.25%+1.25% и две медианные сетевые комиссии дают около $0.056 (2.79% начального номинала), с двумя p90 network ≈$0.081 (4.05%). Это два сценария издержек, не p90 всего round-trip и не прогноз чистой доходности.

## Как читать JSON

- **История** берётся через `getSignaturesForAddress(pool)` и `getTransaction` уровня finalized, только точный пул. `network` сведён по транзакциям, `venue` по событиям: несколько свайпов в одной транзакции не умножают её сетевую комиссию. Сумма venue — разница gross и net по полям события; для подтверждённого `BuyExactQuoteIn` / `BuyExactQuoteInV2` порядок полей иной, сверяются обе арифметические связи. Поля LP/protocol/creator показываются отдельно. При неполном payload creator и остаток неизвестны. В динамических/маршрутизированных сделках поля не означают, что получатель комиссии обязательно создатель: в частности возможны [holder rewards/cashback](https://pump.fun/docs/fees). Не добавляй LP/protocol/creator повторно к `gross`. Поле `quote` до venue, все суммы в лампортах, ставки в bps. 1 SOL = 1 млрд лампортов.
- **Priority** для legacy/v0 выводится только из известного compute budget с проверкой против `meta.fee` и суммы базовых подписей; для v1 — из `transactionConfig` с той же сверкой. Если split не доказан, он не входит в статистику priority. Переводы на [опубликованные адреса Jito](https://docs.jito.wtf/lowlatencytxnsend/#gettipaccounts) считаются отдельно и только внутри той же транзакции; другие tip providers / bundle tips могут быть невидимы. Нулевое наблюдаемое значение не доказывает нулевые сторонние tips. `account_funding` — gross System createAccount funding, не чистая плата и не учитывает возврат при закрытии. Failed pool-referencing включает только включённые в блок попытки, и не все из них точно swaps.
- **WS** сопоставляет по одной подписи и слоту, первый приход в каждой группе, полученные локально интервалы — monotonic. `blockTime` — оценка в секундах по подмножеству observed slots, не измерение абсолютной задержки в миллисекундах. Сетевые обрывы, дубликаты, защитные пропуски и непарные события видны в JSON. Медиана обычная, p90 — nearest rank. Ноль событий не измеряет p50/p90.
- Не измерены согласование цены/quote → отправка → исполнение собственной заявки, пропущенные до включения попытки, локальная смена цены, price impact/slippage и сторонние тарифы терминала. Для paper replay не заполнять пропуски старой ценой; отдельно стрессировать задержку, неисполнение и сетевые комиссии. Не применять один fee tier ко всем токенам. Стартовый block0 fee bonding curve не имеет отношения к этой выборке PumpSwap.

Источники: [официальный PumpSwap IDL](https://github.com/pump-fun/pump-public-docs/blob/main/idl/pump_amm.json), [Solana: комиссии](https://solana.com/developers/docs/core/fees/fee-structure), [форматы RPC](https://solana.com/developers/docs/rpc/json-structures), [logsSubscribe](https://solana.com/developers/docs/rpc/websocket/logssubscribe), [getBlockTime](https://solana.com/developers/docs/rpc/http/getblocktime), [депозит аккаунта](https://solana.com/developers/docs/core/rent).
