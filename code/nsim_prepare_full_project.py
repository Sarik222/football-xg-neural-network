"""Подготовка полного проекта Нейросимулятора из таблицы CSV."""

from copy import deepcopy

import pandas as pd
from lxml import etree

from study import DATA, FEATURES, ROOT


def main():
    models = ROOT / 'neurosimulator' / 'models'
    project = etree.parse(str(models / 'football_40.np4'))
    table = pd.read_csv(DATA / 'dataset.csv')
    portions = {
        'TrainData': table[table.season <= 2023],
        'TestData': table[table.season == 2024],
        'CheckData': table[table.season == 2025],
    }

    # Беру структуру строк из сохранённого проекта симулятора.
    for name, rows in portions.items():
        dataset = project.xpath(f'//DataSet[@Name="{name}"]')[0]
        template = deepcopy(dataset[0])
        for node in list(dataset):
            dataset.remove(node)
        for row in rows[[*FEATURES, 'points']].itertuples(index=False, name=None):
            node = deepcopy(template)
            for block in node:
                field = block.get('Name')
                values = row[:4] if field == 'Input' else row[4:] if field == 'Ideal' else [0]*len(block)
                assert len(values) == len(block)
                for item, value in zip(block, values):
                    item.set('Value', format(value, '.15g'))
            dataset.append(node)

    output = models / 'football_full_input.np4'
    project.write(str(output), encoding='utf-8', xml_declaration=True)
    print(output.name)


if __name__ == '__main__':
    main()
