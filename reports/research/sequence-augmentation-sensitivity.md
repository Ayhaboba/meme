# Переобучение с данными 9–10 июля: отдельно от основного результата

**Дополнительные данные не дали преимущества.** При неизменных порогах базовая модель перестала входить и дошла до тех же $20, что WAIT. Transformer также остался на WAIT. Это отсутствие входов, а не плюс и не победа над случайным входом.

В [основном эксперименте](sequence-retrain-results.md) модели обучены на 8 160 июльских последовательностях. Здесь использованы те же baseline ridge/logistic и Transformer, но [добавлены](sequence-data-early-augmentation.md) 7 802 непересекающиеся последовательности 9–10 июля **только** в обучение. Итого 15 962 / 6 310 / 3 335. Все октябрьские строки побайтно совпадают. Порог базовой политики остаётся `предсказанное нетто > 0, вероятность цены выхода ≥ 0,90`; политика Transformer остаётся `WAIT`, как в основном прогоне. Пороги повторно **не** выбирались. Обе модели реально заново подогнаны: CPU, 8 эпох Transformer, seed 2026, 400 зафиксированных случайных траекторий при наличии сопоставимых сигналов. Счёт $20, лот $0,75, одна позиция, те же сценарии расходов.

|Модель / набор обучения|Сигналы на позднем октябре|Покупки → выходы с ценой / неизвестные|Свободно, база / стресс|Brier доступности ↓|MAE известных результатов ↓|
|---|---:|---:|---:|---:|---:|
|Ridge/logistic, основной|13|4 → 3 / 1|$18,2751 / $18,2301|0,134621|30,7481 п.п.|
|Ridge/logistic, расширенный|0|0 → 0 / 0|$20 / $20|0,134010|30,7737 п.п.|
|Transformer, основной|0|0 → 0 / 0|$20 / $20|0,133520|30,6023 п.п.|
|Transformer, расширенный|0|0 → 0 / 0|$20 / $20|0,132722|30,9344 п.п.|

Brier рассчитан по одним и тем же 2 742 меткам доступности после входа; MAE по 2 311 исходам с известной ценой. Небольшое снижение Brier не сопровождается снижением ошибки денег ни у одной модели. У Transformer после дополнительного обучения было 132 оценки нетто выше нуля **до** правил входа против 0 в исходном запуске. Они не являются сигналами: правило осталось WAIT по исходной регистрации. По той же причине 37 положительных сырых оценок ridge не превратились в сигналы после порога доступности. На расширенном варианте нет сигналов, к которым можно подобрать случайные альтернативы. Нулевая приватная траектория контроля на $20 и пустой доверительный интервал не свидетельствуют о сравнительном преимуществе. На позднем октябре всего один уже наблюдавшийся UTC-день.

Контроль с заранее фиксированной активностью не изменился: 18 сигналов, четыре покупки, три известных выхода, одна неопределённая позиция, $19,5482 свободно и $0,75 заблокировано в базе. Это полезная проверка, что переклейка тренировочной части не поменяла контрольный рынок или бухгалтерию. Никаких весов для продакшена, просмотра закрытого августа или реальных заявок.

## Повторить без переустановки порогов

Сначала соберите основной и расширенный корпусы по ссылкам выше и сохраните JSON регистрации из основного запуска через `--freeze-out`. Из корня репозитория (Python с NumPy и PyTorch; при проверке 2.16.0+cpu):

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
python3 -B - sequence-plus.jsonl sequence-plus.manifest.json core-freeze.json <<'PY'
from argparse import Namespace
import json
from pathlib import Path
import sys
from unittest.mock import patch
from research.sequence_retrain import run

corpus, manifest, frozen = sys.argv[1:]
freeze = json.loads(Path(frozen).read_text())
assert freeze["freeze_sha256"] == "eddbe1dd46a5d7238d3a0e9c8187829ff447fb0b7a24febc4cb6481cc4387dbb"
assert freeze["policies"] == {"ridge_logistic": [0., .90], "transformer": None}
assert freeze["boundaries"] == [1792078030, 1792097304] and freeze["seed"] == 2026
locked = iter((tuple(freeze["policies"]["ridge_logistic"]), None))
args = Namespace(corpus=corpus, manifest=manifest, tier="archive_proxy",
                 validation_start=None, test_start=None, device="cpu",
                 epochs=8, mc=400, seed=2026, candidate_dir=None,
                 freeze_out=None, skip_transformer=False)
# The frozen parameters replace only the policy-selection function, not fitting or accounting.
with patch.object(run, "freeze_policy", lambda *_: next(locked)):
    result = run.fit_evaluate(args)
assert next(locked, "complete") == "complete"
assert result["freeze_sha256"] == freeze["freeze_sha256"]
assert not result["transformer_unavailable"]
assert result["sha256_corpus"] == "17952e1601decdc43aa4a7c1718471f2ad2bcf17bc2ce4f41b96ed277dc6be2e"
assert [result["splits"][k]["rows"] for k in ("train", "validation", "test")] == [15962,6310,3335]
print(json.dumps(result, indent=2, allow_nan=False))
PY
```

Контракт исполнения использует архивное, а не каузальное время события. Предсказательные и финансовые итоги только диагностические. Чтобы сравнить реальное правило входа, нужен новый поток с подтверждением котировки до решения, заранее зарегистрированный кандидат и многодневное сравнение с WAIT и сопоставимым рандомом.
