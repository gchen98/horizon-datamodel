
import glob
import json
from pathlib import Path
import pandas as pd


RAW_GLOB = "../data/raw/water_use/*.json"

def load_items(pattern=RAW_GLOB):
    return [i for f in sorted(glob.glob(pattern)) for i in json.loads(Path(f).read_text())["items"]]


def main():
    csv_filename='water_use.csv'
    dataset = []

    for item in load_items():
        row_map = {'id': item.get('id', ''), 'title': item.get('title', ''),
                   'has_children': item.get('hasChildren', ''),
                   'parentId': item.get('parentId', ''),
                   'summary': item.get('summary', '')}

        def flatten(listname: str,item1):
            if listname in item1:
                for subitem in item1[listname]:
                    for k, v in subitem.items():
                        if isinstance(v,str):
                            row_map[listname + '_' + k] = v
                        elif isinstance(v,dict):
                            for k2,v2 in v.items():
                                if isinstance(v2,str):
                                    row_map[listname+'_'+k+'_'+'k2'] = v2

        flatten('contacts',item)

        flatten('tags',item)

        flatten('distributionLinks',item)
        flatten('files',item)

        flatten('weblinks',item)
        dataset.append(row_map)
    df = pd.DataFrame(dataset)
    df.to_csv(csv_filename, index=False)


if __name__=='__main__':
    main()




