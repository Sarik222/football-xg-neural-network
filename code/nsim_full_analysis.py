"""Проверка прогноза Нейросимулятора на полном тестовом сезоне."""

import json

import numpy as np
import pandas as pd
from lxml import etree

from study import DATA, FEATURES, OUT, ROOT, metrics


def values(dataset, field):
    rows = dataset.xpath(f'./DataRow/Array[@Name="{field}"]')
    return np.array([[float(value.get('Value')) for value in row] for row in rows])


def main():
    simulator = ROOT / 'neurosimulator'
    project = etree.parse(str(simulator / 'models' / 'football_full_40.np4'))
    dataset = pd.read_csv(DATA / 'dataset.csv')
    datasets = {node.get('Name'): node for node in project.xpath('//DataSet')}
    portions = {
        'TrainData': dataset[dataset.season <= 2023],
        'TestData': dataset[dataset.season == 2024],
        'CheckData': dataset[dataset.season == 2025],
    }

    # Сверяю состав выборок и фактические очки с основным экспериментом.
    for name, rows in portions.items():
        assert np.allclose(values(datasets[name], 'Input'), rows[FEATURES].to_numpy())
        assert np.array_equal(values(datasets[name], 'Ideal')[:, 0], rows.points.to_numpy())

    check = datasets['CheckData']
    actual = portions['CheckData'].points.to_numpy()
    predictions = values(check, 'Calced')[:, 0]
    errors = abs(predictions - actual)
    assert np.allclose(errors, values(check, 'Error')[:, 0], rtol=0, atol=1e-4)
    comparison = pd.read_csv(OUT / 'test_predictions.csv')
    assert np.array_equal(comparison[['fixture_id', 'club']].to_numpy(),
                          portions['CheckData'][['fixture_id', 'club']].to_numpy())
    assert np.array_equal(comparison.points.to_numpy(), actual)
    comparison['prediction_simulator'] = predictions
    comparison['absolute_error_simulator'] = errors
    comparison.to_csv(simulator / 'results' / 'nsim_full_test.csv', index=False)
    stats = {
        'train_rows': len(portions['TrainData']),
        'validation_rows': len(portions['TestData']),
        'test_rows': len(actual),
        'simulator': metrics(actual, predictions),
        'linear': metrics(actual, comparison.prediction_linear.to_numpy()),
        'python_perceptron': metrics(actual, comparison.prediction_nn.to_numpy()),
    }
    (simulator / 'results' / 'nsim_full_summary.json').write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
