# Klasifikasi Sampah dengan ResNet18

Aplikasi web untuk mengenali 6 jenis sampah: cardboard, glass, metal,
paper, plastic, dan trash.

**Demo:** https://klasifikasi-sampah-hbab8woayxujbfiv8tegzw.streamlit.app/

![Demo](assets/demo.png)

## Dataset

[TrashNet](https://www.kaggle.com/datasets/feyzazkefe/trashnet) (lisensi MIT).
Pembagian: 70% train, 15% validasi, 15% test.

## Metode

- Transfer learning ResNet18 (hanya lapisan akhir yang dilatih)
- Augmentasi: crop, flip, rotasi
- Class weight untuk mengatasi data tidak seimbang

## Hasil

| Metrik                    | Nilai |
| ------------------------- | ----- |
| Test accuracy             | 78%   |
| Macro F1                  | 0.77  |
| Akurasi pada foto sendiri | 7/10  |

![Confusion matrix](assets/confusion_matrix.png)

## Cara menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```
