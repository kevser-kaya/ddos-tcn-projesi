\# Kurumlar Arası Ortak DDoS Savunması İçin Gizliliği Koruyan Federe TCN Modeli



\## 1. Proje Hakkında



Bu proje, farklı kurumların kendi ağ trafiği verilerini diğer kurumlarla paylaşmadan ortak bir DDoS saldırı tespit modeli geliştirebilmesini amaçlamaktadır.



Bu amaçla Federe Öğrenme (Federated Learning) yaklaşımı ve Zamansal Evrişimli Ağlar (Temporal Convolutional Network - TCN) kullanılmıştır.



Model eğitiminde FedAvg (Federated Averaging) algoritması uygulanarak farklı kurumlarda eğitilen model ağırlıkları birleştirilir. Böylece ham verilerin merkezi bir sunucuda toplanmasına gerek kalmadan ortak bir model oluşturulur.



\## 2. Projenin Amacı



\- DDoS saldırılarını tespit edebilen bir derin öğrenme modeli geliştirmek.

\- Kurumların ham ağ trafiği verilerini paylaşmadan ortak model eğitmesini sağlamak.

\- Federe öğrenme yaklaşımının performansını incelemek.

\- Yerel, merkezi ve federe öğrenme modellerinin sonuçlarını karşılaştırmak.

\- Farklı kurumların veri dağılımlarının model performansına etkisini değerlendirmek.



\## 3. Kullanılan Teknolojiler



\- Python

\- PyTorch

\- NumPy

\- Pandas

\- Scikit-learn

\- Temporal Convolutional Network (TCN)

\- Federated Learning

\- FedAvg

\- CIC-DDoS2019 veri seti

\- Parquet veri formatı



\## 4. Proje Yapısı



```text

ddos\_tcn\_projesi/

│

├── data/                  # Veri seti dosyaları

│

├── modeller/              # Eğitilen model kayıtları

│

├── federe\_tcn.py          # TCN modeli ve FedAvg eğitimi

├── on\_isleme.py           # Veri ön işleme işlemleri

├── kesfet.py              # Keşifsel veri analizi

├── karsilastirma.py       # Model karşılaştırmaları

├── kurum2\_analiz.py       # Kurum 2 veri ve performans analizi

│

├── .gitignore

└── README.md

```



\## 5. Python Dosyalarının Açıklamaları



| Dosya | Açıklama |

|---|---|

| `federe\_tcn.py` | TCN model mimarisini oluşturur, kurumlarda yerel eğitim gerçekleştirir ve FedAvg algoritmasıyla model ağırlıklarını birleştirir. En iyi modeli kaydeder. |

| `on\_isleme.py` | Veri temizleme, etiket dönüştürme, kurumlara veri dağıtma ve model için veri hazırlama işlemlerini gerçekleştirir. |

| `kesfet.py` | Veri setindeki dosya sayısını, toplam kayıt sayısını, sütun yapılarını, eksik değerleri ve etiket dağılımlarını inceler. |

| `karsilastirma.py` | Yerel TCN, merkezi TCN ve federe TCN modellerinin performanslarını karşılaştırır. |

| `kurum2\_analiz.py` | Kurum 2'nin eğitim ve test verilerindeki normal ve saldırı dağılımlarını inceler. Kayıtlı federe modelin test performansını değerlendirir. |



\## 6. Veri Seti



Projede CIC-DDoS2019 veri seti kullanılmaktadır.



Veriler Parquet formatında işlenmekte ve üç farklı kuruma dağıtılmaktadır.



Veri hazırlama aşamasında kurumların eğitim ve test verileri oluşturulur. Veri dağılımı senaryoları olarak dengeli (`dengeli`) ve görülmemiş saldırı senaryosu (`unseen`) desteklenmektedir.



Ham veri dosyaları proje içerisinde `data/` klasöründe tutulur.



\## 7. Model Mimarisi ve Eğitim Yöntemi



Projede zamansal özellikleri öğrenebilmek amacıyla Temporal Convolutional Network (TCN) mimarisi kullanılmıştır.



Federe öğrenme sürecinde FedAvg algoritması uygulanmaktadır.



Eğitim süreci genel olarak şu adımlardan oluşur:



1\. Veri seti ön işleme aşamasından geçirilir.

2\. Veriler üç farklı kuruma dağıtılır.

3\. Her kurum kendi eğitim verileri üzerinde yerel model eğitimi gerçekleştirir.

4\. Kurumlardan elde edilen model ağırlıkları FedAvg algoritmasıyla birleştirilir.

5\. Ortak model farklı kurumların test verileri üzerinde değerlendirilir.

6\. En iyi genel F1-Score değerine sahip model kaydedilir.



\## 8. Kurulum



Projeyi çalıştırabilmek için Python ve gerekli kütüphanelerin kurulması gerekir.



Gerekli kütüphaneler:



```bash

pip install numpy pandas scikit-learn torch pyarrow

```



\## 9. Projenin Çalıştırılması



\*\*Veri setini incelemek için:\*\*



```bash

python kesfet.py

```



\*\*Federe TCN modelini eğitmek için:\*\*



```bash

python federe\_tcn.py

```



\*\*Yerel, merkezi ve federe modelleri karşılaştırmak için:\*\*



```bash

python karsilastirma.py

```



\*\*Yalnızca kayıtlı federe modeli değerlendirmek için:\*\*



```bash

python karsilastirma.py --sadece-federe

```



\*\*Kurum 2 analizini gerçekleştirmek için:\*\*



```bash

python kurum2\_analiz.py

```



\## 10. Değerlendirme Metrikleri



Modellerin performansını değerlendirmek için aşağıdaki metrikler kullanılmaktadır:



\- \*\*Accuracy:\*\* Doğru tahminlerin toplam tahminlere oranı.

\- \*\*Precision:\*\* Saldırı olarak tahmin edilen örneklerin ne kadarının gerçekten saldırı olduğu.

\- \*\*Recall:\*\* Gerçek saldırı örneklerinin ne kadarının doğru tespit edildiği.

\- \*\*F1-Score:\*\* Precision ve Recall değerlerinin harmonik ortalaması.

\- \*\*False Positive Rate (FPR):\*\* Normal örneklerin yanlışlıkla saldırı olarak sınıflandırılma oranı.

\- \*\*Confusion Matrix:\*\* Doğru ve yanlış sınıflandırmaların dağılımı.



\## 11. Model Çıktısı



Eğitim sonucunda en iyi federe model aşağıdaki konuma kaydedilir:



```text

modeller/federe\_tcn.pt

```



Kaydedilen model daha sonraki değerlendirme ve tahmin işlemlerinde yeniden kullanılabilir.



\---



\*\*Not:\*\* Veri seti dosyaları ve büyük boyutlu model çıktıları GitHub deposuna eklenmeden önce `.gitignore` ayarları kontrol edilmelidir.

