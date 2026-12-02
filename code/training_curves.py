"""Кривые обучения и разбор одного прогноза сети."""

import json

import numpy as np
import pandas as pd

from plots import BLUE, CHARTS, COPPER, DARK, GREY, Plot, number
from study import DATA, FEATURES, OUT, SEEDS, fit_network, metrics, predict

EPOCHS = (0, 1, 2, 5, *range(10, 401, 10))
INPUT_NAMES = ('Свои xG', 'Допущенные xG', 'Разница xG соперника', 'Домашнее поле')


def draw_curves(history):
    p = Plot(1440, 680)
    p.label(89, 46, 'Как обучалась сеть в Python', 36, 'lt', bold=True)
    p.label(89, 99, 'RMSE, очки', 25, 'lt')
    columns = ('train_rmse', 'validation_rmse')
    bottom = np.floor(history[list(columns)].min().min() * 20) / 20
    top = np.ceil(history[list(columns)].max().max() * 20) / 20
    levels = np.arange(bottom, top + .001, .05)
    x, y = p.axes((95, 140, 1330, 485), (0, 400), (bottom, top),
                  range(0, 401, 50), levels, 0, 2)
    for column, color in zip(columns, (BLUE, COPPER)):
        points = list(zip(map(x, history.epoch), map(y, history[column])))
        p.d.line(points, fill=color, width=6, joint='curve')
        px, py = points[-1]
        p.d.ellipse((px - 6, py - 6, px + 6, py + 6), fill=color)
    p.label(712, 541, 'Шаг обучения', 25, 'mm')
    final = history.iloc[-1]
    for left, color, label, value in (
        (105, BLUE, 'Обучение', final.train_rmse),
        (550, COPPER, 'Валидация', final.validation_rmse),
    ):
        p.d.line((left, 595, left + 53, 595), fill=color, width=6)
        p.label(left + 65, 595, f'{label} на шаге 400   {number(value, 3)}', 25)
    p.label(105, 636, 'Для каждого шага усреднены прогнозы 25 запусков. Тест в кривые не входит.',
            23, color=GREY)
    p.save(CHARTS / 'training_curves.png')


def draw_prediction(example):
    p = Plot(1440, 550)
    p.label(68, 34, 'Как сеть получила прогноз для «Арсенала»', 36, 'lt', bold=True)
    p.label(68, 86, 'Домашний матч против «Борнмута», 11 апреля 2026 года', 25, 'lt', color=GREY)
    boxes = (
        (68, 453, '4 исходных входа', [
            f'{key}   {number(value, 3) if i < 3 else int(value)}'
            for i, (key, value) in enumerate(zip(INPUT_NAMES, example['inputs']))
        ]),
        (512, 904, 'Один скрытый слой', [
            f'Первый нейрон   {number(example["hidden"][0], 3)}',
            f'Второй нейрон   {number(example["hidden"][1], 3)}',
            'После tanh.', 'Входы стандартизованы.',
        ]),
        (963, 1372, 'Один выход', [
            'Взвешиваю два ответа',
            'и возвращаю к шкале очков.',
            f'Прогноз запуска   {number(example["single_prediction"], 3)}',
        ]),
    )
    for left, right, title, labels in boxes:
        p.d.rounded_rectangle((left, 149, right, 385), 13, fill='#eff4f8', outline='#c3d1db', width=2)
        p.label(left + 23, 182, title, 27, 'lt', color=BLUE, bold=True)
        for i, label in enumerate(labels):
            p.label(left + 23, 239 + 35*i, label, 22)
    for left in (465, 916):
        p.d.line((left, 267, left + 34, 267), fill=BLUE, width=4)
        p.d.polygon(((left + 34, 267), (left + 24, 261), (left + 24, 273)), fill=BLUE)
    p.label(68, 431, f'Средний прогноз по 25 запускам   {number(example["ensemble_prediction"], 3)} очка',
            28, color=DARK, bold=True)
    p.label(68, 480, f'Фактический результат матча   {example["actual_points"]} очков', 25, color=GREY)
    p.save(CHARTS / 'prediction_example.png')


def main():
    dataset = pd.read_csv(DATA / 'dataset.csv')
    train = dataset[dataset.season <= 2023]
    validation = dataset[dataset.season == 2024]
    test = dataset[dataset.season == 2025]
    raw_train = train[FEATURES].to_numpy()
    mean, deviation = raw_train.mean(axis=0), raw_train.std(axis=0)
    x, xv, xt = [(part[FEATURES].to_numpy() - mean) / deviation
                 for part in (train, validation, test)]
    monitored = np.concatenate((x, xv))
    summary = json.loads((OUT / 'summary.json').read_text(encoding='utf-8'))
    best = summary['best']
    checkpoint = {epoch: index for index, epoch in enumerate(EPOCHS)}
    accumulated = np.zeros((len(EPOCHS), len(monitored)))

    def observe(epoch, weights):
        # Смотрю на валидацию, но веса по ней не обновляю.
        if epoch in checkpoint:
            accumulated[checkpoint[epoch]] += predict(monitored, weights)

    models = [fit_network(x, train.points.to_numpy()/3, best['width'], seed, best['l2'],
                          observe=observe)[0] for seed in SEEDS]
    average = accumulated / len(models)
    history = pd.DataFrame({
        'epoch': EPOCHS,
        'train_rmse': np.sqrt(np.mean((average[:, :len(x)] - train.points.to_numpy())**2, axis=1)),
        'validation_rmse': np.sqrt(np.mean((average[:, len(x):] - validation.points.to_numpy())**2, axis=1)),
    })
    saved_test = pd.read_csv(OUT / 'test_predictions.csv')
    test_predictions = np.mean([predict(xt, weights) for weights in models], axis=0)
    # Сверяю расчёт с прогнозами из основного эксперимента.
    assert np.allclose(test_predictions, saved_test.prediction_nn, rtol=0, atol=1e-10)
    assert np.isclose(history.iloc[-1].validation_rmse,
                      summary['metrics']['Персептрон']['val']['rmse'], rtol=0, atol=1e-10)

    i = np.flatnonzero((test.club == 'Arsenal') & (test.opponent == 'Bournemouth') & (test.home == 1))[0]
    w, b, v, c = models[0]
    hidden_sum = xt[i] @ w + b
    hidden = np.tanh(hidden_sum)
    example = {
        'inputs': test.iloc[i][FEATURES].astype(float).tolist(),
        'standardized_inputs': xt[i].tolist(),
        'hidden_weights': w.tolist(),
        'hidden_bias': b.tolist(),
        'hidden_sum': hidden_sum.tolist(),
        'hidden': hidden.tolist(),
        'output_weights': v.tolist(),
        'output_bias': float(c),
        'scaled_output': float(hidden @ v + c),
        'single_prediction': float(predict(xt[i], models[0])),
        'ensemble_prediction': float(test_predictions[i]),
        'actual_points': int(test.iloc[i].points),
    }
    stats = {
        'start': history.iloc[0].to_dict(),
        'finish': history.iloc[-1].to_dict(),
        'lowest_measured_validation': history.loc[history.validation_rmse.idxmin()].to_dict(),
        'test': metrics(test.points.to_numpy(), test_predictions),
        'example': example,
    }
    history.to_csv(OUT / 'training_curves.csv', index=False)
    (OUT / 'training_details.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')
    draw_curves(history)
    draw_prediction(example)
    print(json.dumps({key: stats[key] for key in ('start', 'finish', 'lowest_measured_validation', 'test')},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
