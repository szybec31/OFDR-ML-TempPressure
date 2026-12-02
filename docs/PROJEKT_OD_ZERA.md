# Projekt OFDR-ML-TempPressure od zera

### Wszystko, co zrobiliśmy, wytłumaczone tak, jakbyś nie znał ani fizyki, ani uczenia maszynowego

Ten dokument opowiada całą historię projektu: co mierzyliśmy, jak działał eksperyment, czym jest uczenie
maszynowe, co zrobiliśmy w pierwszym i drugim semestrze, dlaczego i co z tego wyszło. Nie zakłada żadnej
wiedzy wstępnej. Każde trudne słowo jest wyjaśnione przy pierwszym użyciu, a na końcu jest słowniczek.

Jeżeli chcesz tylko wiedzieć „co wyszło”, przeskocz do rozdziału [13. Wielki obraz](#13-wielki-obraz-co-z-tego-wszystkiego-wynika).

---

## Spis treści

1. [Projekt w jednym akapicie](#1-projekt-w-jednym-akapicie)
2. [Fizyka bez wzorów: jak światłowód może czuć ciepło i ciśnienie](#2-fizyka-bez-wzorów-jak-światłowód-może-czuć-ciepło-i-ciśnienie)
3. [Główny problem: jedna liczba, dwie przyczyny](#3-główny-problem-jedna-liczba-dwie-przyczyny)
4. [Eksperyment z artykułu krok po kroku](#4-eksperyment-z-artykułu-krok-po-kroku)
5. [Haczyk, który odkryliśmy: skąd naprawdę wzięła się temperatura](#5-haczyk-który-odkryliśmy-skąd-naprawdę-wzięła-się-temperatura)
6. [Dane, które dostaliśmy, i błędy, które w nich znaleźliśmy](#6-dane-które-dostaliśmy-i-błędy-które-w-nich-znaleźliśmy)
7. [Od pliku do kilku liczb: jak przygotowaliśmy dane](#7-od-pliku-do-kilku-liczb-jak-przygotowaliśmy-dane)
8. [Uczenie maszynowe od zera](#8-uczenie-maszynowe-od-zera)
9. [Wszystkie modele, których używaliśmy](#9-wszystkie-modele-których-używaliśmy)
10. [Semestr 1: co zrobiliśmy i co poszło nie tak](#10-semestr-1-co-zrobiliśmy-i-co-poszło-nie-tak)
11. [Mail od prowadzącego: plan na semestr 2](#11-mail-od-prowadzącego-plan-na-semestr-2)
12. [Semestr 2: każde zadanie po kolei](#12-semestr-2-każde-zadanie-po-kolei)
13. [Wielki obraz: co z tego wszystkiego wynika](#13-wielki-obraz-co-z-tego-wszystkiego-wynika)
14. [Jak to wygląda w kodzie](#14-jak-to-wygląda-w-kodzie)
15. [Słowniczek](#15-słowniczek)

---

## 1. Projekt w jednym akapicie

Mamy specjalny światłowód (cienkie szklane włókno, którym biegnie światło). Kiedy go podgrzejemy albo ściśniemy,
światło, które się w nim odbija, minimalnie się zmienia. Urządzenie pomiarowe potrafi tę zmianę zmierzyć bardzo
dokładnie, w każdym milimetrze włókna. Kłopot w tym, że zarówno ciepło, jak i ciśnienie zmieniają ten sam
sygnał, więc patrząc na niego nie wiadomo, *co* się zmieniło. Nasz światłowód ma jednak dwa „kanały”, które
reagują na ciepło tak samo, a na ciśnienie przeciwnie. Dzięki temu da się te dwie przyczyny rozdzielić.
**Projekt polegał na sprawdzeniu, jak najlepiej to zrobić:** czy wystarczy prosty wzór fizyczny z artykułu
naukowego, czy lepiej sprawdzą się programy, które same uczą się zależności z danych (uczenie maszynowe).

---

## 2. Fizyka bez wzorów: jak światłowód może czuć ciepło i ciśnienie

### 2.1. Światłowód

Światłowód to bardzo cienka nitka szkła, cieńsza niż włos (nasz ma ok. 0,13 mm średnicy). W środku ma jeszcze
cieńszy „rdzeń”, którym biegnie światło. Tak działają łącza internetowe: światło niesie informację przez
kilometry szkła.

### 2.2. Odcisk palca włókna (rozpraszanie Rayleigha)

Szkło nigdy nie jest idealnie jednorodne. Na poziomie mikroskopijnym ma drobniutkie nierówności zamrożone
w nim podczas produkcji. Gdy światło przez nie przechodzi, malutka część odbija się do tyłu. To zjawisko nazywa
się **rozpraszaniem Rayleigha** (to samo zjawisko sprawia, że niebo jest niebieskie).

Najważniejsze: te nierówności są **losowe, ale stałe**. Każdy milimetr włókna odbija światło w swój własny,
niepowtarzalny sposób. To jak **odcisk palca** wypisany wzdłuż całego włókna.

### 2.3. Co się dzieje, gdy włókno się nagrzeje albo ściśnie

Gdy fragment włókna się nagrzeje, szkło minimalnie się rozszerza i zmienia, jak przewodzi światło. Gdy
ściśniemy je ciśnieniem, dzieje się coś podobnego. W obu przypadkach „odcisk palca” tego fragmentu się **nie
zmienia, tylko przesuwa**: wygląda tak samo, ale w trochę innym kolorze światła.

Analogia: wyobraź sobie melodię zagraną na pianinie. Ciepło nie zmienia melodii, tylko „transponuje” ją
o kilka klawiszy wyżej albo niżej. Wystarczy porównać melodię teraz z melodią nagraną wcześniej i policzyć,
o ile się przesunęła.

To przesunięcie nazywa się **przesunięciem widmowym** i mierzy się je w **gigahercach (GHz)**. Gigaherc to
jednostka częstotliwości, czyli tutaj po prostu „o ile zmienił się kolor światła”. Nie musisz rozumieć
jednostki: ważne, że to jedna liczba, która mówi, jak bardzo dany fragment włókna się zmienił.

### 2.4. Urządzenie: OFDR (Luna OBR 4600)

Urządzenie, którym mierzono dane, to reflektometr **Luna OBR 4600**. Wykonuje pomiar zwany **OFDR**
(Optical Frequency Domain Reflectometry, czyli reflektometria w dziedzinie częstotliwości). W skrócie:

1. Wysyła do włókna światło lasera, płynnie zmieniając jego kolor w szerokim zakresie.
2. Zbiera światło odbite ze wszystkich miejsc włókna.
3. Matematyką (transformatą Fouriera, czyli „rozkładaniem sygnału na składniki”) ustala, które odbicie
   przyszło z którego miejsca.
4. Dla każdego miejsca porównuje obecny „odcisk palca” z zapamiętanym pomiarem wzorcowym i wylicza
   przesunięcie widmowe.

Wynik to **profil**: lista par „położenie wzdłuż włókna → przesunięcie w GHz”, z punktem mniej więcej co
milimetr. Czyli jeden pomiar daje nie jedną liczbę, tylko tysiące liczb wzdłuż włókna. Takie pomiary nazywa
się **rozłożonymi** (ang. *distributed*), bo mierzą wszędzie naraz, a nie w jednym punkcie jak zwykły termometr.

---

## 3. Główny problem: jedna liczba, dwie przyczyny

### 3.1. Dlaczego zwykły światłowód nie wystarczy

Sygnał przesuwa się i od ciepła, i od ciśnienia. Jeśli widzisz, że przesunięcie wynosi np. −30 GHz, nie wiesz,
czy włókno jest cieplejsze, czy bardziej ściśnięte, czy jedno i drugie po trochu.

To jak równanie *a + b = 10*: jedna informacja, dwie niewiadome. Nie da się go rozwiązać.

### 3.2. Rozwiązanie: światłowód K-SHF z dwoma kanałami

Nasz światłowód jest specjalny. Nazywa się **K-SHF** (*K-type side-hole fiber*, światłowód typu K z otworami
bocznymi). Wyprodukowano go na Uniwersytecie Marii Curie-Skłodowskiej w Lublinie dla autorów artykułu.

Ma dwie cechy:

- **Dwie duże dziury** biegnące wzdłuż całego włókna, po obu stronach rdzenia. Przez nie ciśnienie ściska
  rdzeń mocno z jednej strony, a słabo z drugiej.
- **Rdzeń w kształcie elipsy** (lekko spłaszczony), ułożony w określony sposób względem dziur. Stąd literka „K”.

Przez taki rdzeń światło może biec w dwóch „ułożeniach” (fachowo: dwóch **polaryzacjach**). Możesz to sobie
wyobrazić jako dwa niezależne tory w tym samym tunelu. Nazywamy je **kanałem X** (wolnym) i **kanałem Y**
(szybkim). Urządzenie mierzy je osobno.

Jak reagują:

| co się dzieje | kanał X | kanał Y |
|---|---|---|
| +1 °C cieplej | przesunięcie ok. −1,4 GHz | przesunięcie ok. −1,4 GHz (**prawie to samo**) |
| +1 MPa większe ciśnienie | ok. **+0,7** GHz | ok. **−1,9** GHz (**przeciwny kierunek**) |

(MPa, megapaskal, to jednostka ciśnienia. 1 MPa to mniej więcej ciśnienie 100 metrów wody, czyli 4–5 razy
więcej niż w oponie samochodu. Nasze pomiary sięgały 10 MPa.)

Teraz mamy **dwie informacje i dwie niewiadome**, więc da się je rozdzielić.

### 3.3. Suma i różnica: składowa wspólna m i różnicowa d

Prosty trik ułatwia zrozumienie, dlaczego to działa:

- **Składowa wspólna** `m = (X + Y) / 2`, czyli średnia obu kanałów. Ciepło przesuwa oba kanały razem, więc
  średnia mocno reaguje na temperaturę. Ciśnienie pcha kanały w przeciwne strony, więc w średniej prawie się
  znosi. **m to prawie czysty termometr.**
- **Składowa różnicowa** `d = X − Y`, czyli różnica kanałów. Ciepło przesuwa oba kanały o tyle samo, więc
  w różnicy znika. Ciśnienie rozsuwa kanały, więc różnica mocno rośnie (o ok. 0,7 − (−1,9) = 2,6 GHz na
  każde MPa). **d to prawie czysty manometr** (miernik ciśnienia).

Analogia: dwaj świadkowie opisują ten sam wypadek. Tam, gdzie mówią to samo, jest prawda o jednej rzeczy
(temperaturze). Tam, gdzie się różnią, jest informacja o drugiej (ciśnieniu).

Te dwie wielkości, m i d, prowadzący zaproponował w mailu i stały się one jednym z głównych tematów
drugiego semestru.

### 3.4. Wzór z artykułu

Autorzy artykułu opisali zachowanie każdego kanału prostym wzorem:

```
przesunięcie kanału = A · ΔT² + B · ΔT + C · p
```

- **ΔT** (czytaj „delta T”) to zmiana temperatury względem stanu początkowego, w °C,
- **p** to ciśnienie w MPa,
- **A, B, C** to stałe liczby (współczynniki), inne dla kanału X i dla kanału Y.

Po ludzku: przesunięcie to „trochę zakrzywiona” funkcja temperatury (człon z kwadratem, ΔT², sprawia, że
linia jest lekko wygięta) plus prosta funkcja ciśnienia.

Mamy dwa takie równania (dla X i dla Y) i dwie niewiadome (ΔT i p), więc z pomiaru obu kanałów można
wyliczyć i temperaturę, i ciśnienie. To nazywamy **odwracaniem modelu**: model mówi „z temperatury
i ciśnienia wynika taki sygnał”, a my pytamy odwrotnie „z jakiej temperatury i ciśnienia wynika ten sygnał?”.
W kodzie robi to funkcja, która rozwiązuje równanie kwadratowe (to samo z liceum, z deltą).

Żeby wzór działał, trzeba najpierw znać liczby A, B, C. Wyznaczenie ich na podstawie pomiarów o znanej
temperaturze i ciśnieniu to **kalibracja**. To, *jak* się kalibruje, okazało się w projekcie kluczowe.

---

## 4. Eksperyment z artykułu krok po kroku

Dane pochodzą z artykułu: Bednarek, Mergo, Olszewski, Statkiewicz-Barabach, *„Characterization of a K-type
side-hole polarization-maintaining fiber for simultaneous distributed pressure and temperature sensing”*,
Optics Express 34(2), 2026. Autorzy są z Politechniki Wrocławskiej i UMCS.

### 4.1. Sprzęt

- **Komora ciśnieniowa**: gruby, stalowy, szczelnie zamykany pojemnik. Do środka włożono ok. 5 m światłowodu
  zwiniętego w pętle o średnicy 5 cm.
- **Pompa hydrauliczna** (Additel 946A) z olejem mineralnym i cyfrowym manometrem. Pompuje olej do komory,
  więc ciśnienie na włókno jest dokładnie znane z manometru.
- **Płyta grzewcza** (CAT H30/30D), na którą stawiano komorę, przykrytą osłoną termiczną.
- **Termopara**: dokładny elektroniczny termometr (0,1 °C), który można włożyć do środka komory.
- **Przełącznik optyczny i kontrolery polaryzacji**: pozwalały mierzyć osobno kanał X i kanał Y.
  Pomiar jednego i drugiego kanału dzieli ok. 5 sekund, więc **X i Y to dwa osobne pomiary**, a nie jeden.
- **Reflektometr Luna OBR 4600**.

### 4.2. Trzy rodzaje pomiarów w artykule

1. **Sam wpływ ciśnienia.** Temperatura pokojowa, ciśnienie od 0 do 20 MPa co 0,5 MPa. Wynik: przesunięcie
   rośnie liniowo z ciśnieniem, +0,7 GHz/MPa dla X i −1,9 GHz/MPa dla Y.
2. **Sam wpływ temperatury.** Komora bez pompy, termopara w środku, temperatura od 25 do ok. 190 °C.
   Wynik: oba kanały reagują prawie tak samo, ok. −1,4 do −1,5 GHz na stopień, z lekką krzywizną.
3. **Pomiary jednoczesne.** Komora podłączona do pompy i jednocześnie podgrzewana. Temperatura do ok.
   46 °C powyżej pokojowej, ciśnienie do 10 MPa. **To są dane, które dostaliśmy.** (Wyższe temperatury nie
   były możliwe, bo klej uszczelniający miejsca, w których włókno wychodzi z komory, miękł i komora
   przestawała trzymać ciśnienie.)

Autorzy na podstawie pomiarów 1 i 2 wyznaczyli A, B, C i pokazali, że wzorem z punktu 3.4 da się odtworzyć
temperaturę i ciśnienie z dokładnością ok. 0,1 °C i 0,1 MPa.

### 4.3. Jak wyglądała jedna seria pomiarowa

Z czasów zapisanych w plikach odtworzyliśmy przebieg typowej serii:

1. Płyta grzewcza nastawiona na jedną temperaturę. Czekanie, aż wszystko się ustabilizuje.
2. **10 szybkich pomiarów przy 0 MPa** (co ok. 6 s). To nazywamy **`zero_start`**.
3. Kolejne ciśnienia: 0,1; 0,2; 0,5; 1; 2; …; 10 MPa. Przy każdym 10 szybkich pomiarów.
4. Na końcu (w części serii) zrzucenie ciśnienia do zera i znowu 10 pomiarów: **`zero_end`**.

Cała seria trwała ok. 36–55 minut. **Każda seria to jedna temperatura i jeden dzień pomiarów.** Było 9 serii,
mierzonych od czerwca do września 2025.

---

## 5. Haczyk, który odkryliśmy: skąd naprawdę wzięła się temperatura

To jedno z najważniejszych odkryć projektu, więc tłumaczymy je dokładnie.

### 5.1. Dwie „temperatury” w danych

Nazwa każdego folderu z danymi koduje dwie liczby, np. `DT24.7_T50_20`:

- `DT24.7`: **zmiana temperatury ΔT = 24,7 °C** (w kodzie `dT` albo `deltaT_label`),
- `T50`: **temperatura nastawiona na płycie grzewczej = 50 °C** (w kodzie `Tp` albo `T_plate_label`),
- `20`: numer serii.

Płyta ma 50 °C, ale włókno w środku grubej stalowej komory nigdy nie nagrzeje się dokładnie tak samo.
Stąd dwie różne liczby.

### 5.2. Co mówi artykuł

W pomiarach jednoczesnych komora była podłączona do pompy, więc **termopary nie dało się włożyć do środka**.
Artykuł podaje, że zmianę temperatury ΔT „zweryfikowano na podstawie odczytów przesunięcia widmowego
z wcześniejszych testów czułości temperaturowej”.

README dołączone do danych mówi to jeszcze jaśniej: folder jest oznaczony „zmianą temperatury wyznaczoną na
podstawie naszych obliczeń”.

Po ludzku: **temperatura we wspólnych pomiarach nie była zmierzona niezależnym termometrem. Została
wyliczona z tego samego sygnału światłowodu**, przy pomocy wcześniejszej kalibracji. Ciśnienie natomiast
było zmierzone porządnie, manometrem pompy.

### 5.3. Co pokazały nasze dane

Dane są z tym zgodne:

| seria | data | dT | Tp | składowa wspólna m przy 0 MPa | m / dT | m / (Tp − 23) |
|---|---|---|---|---|---|---|
| 2 | 04.06.2025 | 16,2 | 42 | −22,20 | −1,371 | −1,169 |
| 19 | 28.08.2025 | 20,5 | 45 | −29,08 | −1,419 | −1,322 |
| 20 | 29.08.2025 | 24,7 | 50 | −35,07 | −1,420 | −1,299 |
| 16 | 19.08.2025 | 27,4 | 55 | −39,03 | −1,424 | −1,220 |
| 21 | 01.09.2025 | 33,0 | 60 | −47,20 | −1,430 | −1,276 |
| 25 | 09.09.2025 | 37,5 | 65 | −53,25 | −1,420 | −1,268 |
| 26 | 10.09.2025 | 41,8 | 70 | −59,98 | −1,435 | −1,276 |
| 27 | 11.09.2025 | 45,7 | 75 | −65,59 | −1,435 | −1,261 |

- Sygnał dzielony przez **dT** daje prawie zawsze tę samą liczbę (ok. −1,42). Zgodność jest „za dobra”, jak
  na niezależny pomiar w grubej komorze, w różne dni, przy różnej temperaturze pokoju.
- Sygnał dzielony przez **temperaturę płyty** „pływa” od −1,17 do −1,32, i to grupami według dnia pomiaru.
  To jest dokładnie to, czego spodziewalibyśmy się po prawdziwym, niedoskonałym przenoszeniu ciepła z płyty
  do włókna.

### 5.4. Dlaczego to takie ważne

Wyobraź sobie egzamin, w którym poprawne odpowiedzi ułożył ten sam nauczyciel, który napisał podręcznik,
z którego się uczysz, i to dokładnie według wzoru z tego podręcznika. Uczeń, który wykuł ten wzór (model
fizyczny), dostanie prawie 100 %. Uczeń, który szuka własnych zależności (uczenie maszynowe), może co
najwyżej dorównać, ale prawie nie ma jak go przebić, bo „prawda” na egzaminie **jest** tym wzorem.

To wyjaśnia, dlaczego **w temperaturze modele uczenia maszynowego nigdy nie pokonały modelu fizycznego**.
Etykieta dT jest w dużej mierze przeliczeniem tego samego sygnału, a błędy temperatury rzędu 0,1 °C należy
czytać jako „zgodność z przelicznikiem autorów”, a nie jako prawdziwą dokładność termometru.

Z ciśnieniem jest inaczej: było mierzone niezależnie, więc **wyniki dla ciśnienia są wiarygodne** i to one są
najmocniejszą częścią projektu.

### 5.5. Co zrobiliśmy z tą wiedzą (zadanie 2 z maila)

Uruchomiliśmy wszystkie modele dwa razy: raz z celem `dT`, raz z celem `Tp` (przełącznik
`"temperature_target"` w konfiguracji). Wyniki:

- Z `Tp` **wszystkie** modele mają błąd temperatury 5–6 razy większy: ok. 0,6–0,9 °C zamiast 0,1–0,2 °C.
- Policzyliśmy „podłogę”: najlepsze możliwe dopasowanie etykiety dowolną gładką funkcją sygnału, bez żadnej
  walidacji. Dla `dT` to 0,12 °C, dla `Tp` **0,74 °C**. Każda temperatura płyty ma własne przesunięcie rzędu
  ±1 °C, którego sygnał w ogóle „nie widzi”. Sygnał wie, jaka jest temperatura włókna, a nie płyty.
- **Błąd ciśnienia jest identyczny dla obu etykiet.** Ciśnienie siedzi w różnicy kanałów d, w której
  temperatura się znosi, więc wybór etykiety temperatury go nie dotyka.

Wniosek dla publikacji: ciśnienie to główny, niezależnie zmierzony wynik. O temperaturze trzeba pisać ostrożnie.

---

## 6. Dane, które dostaliśmy, i błędy, które w nich znaleźliśmy

### 6.1. Jak wyglądają pliki

```
PAKA_AI/
  DT24.7_T50_20/                    <- jedna seria = jedna temperatura
    20_CH1_Y_FAST/                  <- kanał Y
      Switch_channel_1-0MPa-1.txt   <- 0 MPa, pomiar nr 1
      Switch_channel_1-0.5MPa-3.txt <- 0,5 MPa, pomiar nr 3
      ...
    20_CH2_X_SLOW/                  <- kanał X
```

Każdy plik `.txt` to profil z urządzenia: nagłówek z ustawieniami i dwie kolumny, „położenie [m]” oraz
„przesunięcie [GHz]”, od 0 do ok. 13 m włókna.

Liczby:

- **9 serii**, temperatury ΔT: 0; 16,2; 20,5; 24,7; 27,4; 33; 37,5; 41,8; 45,7 °C,
- **14 poziomów ciśnienia**: 0; 0,1; 0,2; 0,5; 1; 2; …; 10 MPa (nie każda seria ma wszystkie),
- ok. **10 powtórzeń** każdego stanu,
- **2540 plików**, czyli 1270 par X/Y, z czego po kontroli jakości zostało **1225**,
- **119 różnych kombinacji** (temperatura, ciśnienie). Taką kombinację nazywamy **stanem** albo **warunkiem**.

### 6.2. Błąd 1: zamienione kanały w jednym folderze

W folderze `DT16.2_T42_02` podfoldery nazywały się `CH1_X_SLOW` i `CH2_Y_FAST`, a we wszystkich innych
odwrotnie. Gdybyśmy to zignorowali, w jednej serii kanały X i Y byłyby pomieszane.

Jak to wykryliśmy automatycznie: wiadomo, że pod wpływem ciśnienia X rośnie, a Y maleje. Program dla każdej
serii sprawdził nachylenia prostych „sygnał vs ciśnienie”. Okazało się, że oznaczenia X/Y były dobre,
zamienione były tylko numery CH1/CH2. Skrypt poprawił nazwy folderów i plików.

### 6.3. Błąd 2: dziwne ciśnienia 11 MPa i 0,01 MPa

W danych pojawiają się pliki z ciśnieniem 11 MPa i 0,01 MPa. Nie były to prawdziwe ciśnienia. To umowne
oznaczenia pomiaru **`zero_end`**, czyli powrotu do 0 MPa na końcu serii. Instrukcja projektu każe je
poprawić na 0 MPa i **nigdy nie uczyć na nich modeli**. Służą tylko do sprawdzenia, czy czujnik po cyklu
ciśnienia wraca do stanu początkowego.

Ablacja (eksperyment „co się stanie, jak to popsujemy”) pokazała, że bez tej korekty błąd ciśnienia rośnie
mniej więcej **10 razy**.

### 6.4. Inne osobliwości

- **Seria ΔT = 16,2 °C jest nietypowa.** Zmierzono ją 2,5 miesiąca przed resztą, jej czułość odbiega od
  pozostałych (m/dT = −1,371 zamiast −1,42) i brakuje w niej niskich ciśnień. W prawie każdym teście to
  najtrudniejszy przypadek.
- **`zero_end` jest tylko w 6 z 9 serii.** W trzech seriach ciśnienie szło w dół, od 10 do 0 MPa, więc nie ma
  pary „zero na początku / zero na końcu”.
- **45 z 1270 par** odrzucono jako słabej jakości (o tym niżej).

---

## 7. Od pliku do kilku liczb: jak przygotowaliśmy dane

Uczenie maszynowe potrzebuje tabeli: wiersz to przykład, kolumny to liczby opisujące przykład. Musieliśmy
zamienić tysiące punktów wzdłuż włókna na kilka liczb.

### 7.1. Inwentaryzacja

Program przechodzi po wszystkich plikach i dla każdego zapisuje jeden wiersz w `inventory.csv`: ścieżkę,
temperaturę, serię, kanał, ciśnienie (po korekcie), typ punktu (`zero_start`, `pressure_point`, `zero_end`),
numer powtórzenia i to, który plik jest jego „parą” z drugiego kanału.

Każdy wiersz dostaje też **flagi ról**, czyli informację, do czego wolno go użyć:

| flaga | co to znaczy |
|---|---|
| `is_temp_calibration` | pomiar przy 0 MPa: służy do kalibracji samej temperatury |
| `is_pressure_calibration` | pomiar w temperaturze pokojowej (ΔT = 0): do kalibracji samego ciśnienia |
| `is_joint_regression` | zwykły pomiar (temperatura i ciśnienie razem): główny zbiór do uczenia |
| `is_repeatability_test` | `zero_end`: tylko do badania powtarzalności, nigdy do uczenia |

### 7.2. ROI: wybieramy fragment włókna w komorze

Włókno ma ok. 13 m, ale w komorze jest tylko jego część. Analizujemy odcinek **od 8,5 m do 12 m**. Taki
wybrany odcinek nazywa się **ROI** (*Region of Interest*, obszar zainteresowania).

### 7.3. Czyszczenie

W ROI zdarzają się pojedyncze dziwne punkty (np. błędy pomiaru). Program:

1. odcina po 2 punkty z każdego brzegu ROI (tam włókno wchodzi i wychodzi z komory),
2. usuwa puste wartości,
3. usuwa punkty „odstające”, czyli takie, które za bardzo różnią się od typowego poziomu sygnału.
   Używamy do tego **mediany** (wartość środkowa) i **MAD** (typowe odchylenie od mediany). Obie miary są
   odporne na pojedyncze śmieci, w przeciwieństwie do zwykłej średniej.
4. Jeżeli po czyszczeniu zostaje mniej niż 90 % punktów, pomiar jest oznaczany jako **słabej jakości**
   (`low_quality`) i nie trafia do eksperymentów.

### 7.4. Cechy: kilka liczb opisujących pomiar

Z oczyszczonego ROI liczymy **cechy**, czyli liczby, które dostanie model:

| cecha | co znaczy po ludzku |
|---|---|
| `mu_X`, `mu_Y` | średnie przesunięcie w kanale X i Y. **Najważniejsze cechy.** |
| `m`, `d` | składowa wspólna i różnicowa (punkt 3.3) |
| `std_X`, `std_Y` | odchylenie standardowe: jak bardzo sygnał „faluje” wzdłuż ROI |
| `iqr_X`, `iqr_Y` | rozstęp międzykwartylowy: to samo, ale odporne na pojedyncze skoki |
| `Xinter` | `mu_X · mu_Y`, cecha zaproponowana w załączniku do instrukcji |

Wynik to plik `paired_features.csv`: **jeden wiersz = jedna para X/Y w jednym stanie**. Wszystkie dalsze
eksperymenty czytają tylko ten plik.

### 7.5. Ważna pułapka: od czego liczymy przesunięcie

Instrukcja kazała liczyć przesunięcie względem pomiaru `zero_start` tej samej serii. Okazało się, że to
zniszczyłoby informację o temperaturze: w jednej serii temperatura jest stała, więc odjęcie zera tej serii
wyzerowałoby całą temperaturę. Pliki z urządzenia mają już przesunięcie liczone względem jednego wspólnego
pomiaru wzorcowego (temperatura pokojowa, 0 MPa), więc używamy go bezpośrednio.

---

## 8. Uczenie maszynowe od zera

### 8.1. Co to jest model

**Model** to przepis, który z liczb wejściowych (cech) robi liczby wyjściowe (przewidywania). U nas:

```
wejście: mu_X, mu_Y (i ewentualnie inne cechy)   →   wyjście: temperatura ΔT i ciśnienie p
```

Wzór z artykułu (punkt 3.4) też jest modelem: napisanym przez fizyków na podstawie wiedzy o świecie.
**Uczenie maszynowe** (ML, *machine learning*) to sposób, w którym przepisu nie pisze człowiek: program sam go
dopasowuje, oglądając przykłady, dla których znamy prawidłową odpowiedź.

Analogia: uczysz dziecko rozpoznawać psy, pokazując mu setki zdjęć z podpisem „pies” / „nie pies”. Nikt nie
podaje mu definicji psa, samo wyłapuje zależności.

### 8.2. Trening i test, czyli nauka i egzamin

Dane dzielimy na dwie części:

- **zbiór treningowy**: przykłady, na których model się uczy (zna odpowiedzi),
- **zbiór testowy**: przykłady, które model widzi pierwszy raz. Porównujemy jego odpowiedzi z prawdziwymi.

Ocenia się wyłącznie wynik na teście, tak jak ocenia się egzamin, a nie zadania z zeszytu, które uczeń
przepisał z rozwiązaniami.

### 8.3. Przeciek, czyli ściąganie

**Przeciek danych** (*data leakage*) to sytuacja, w której model na egzaminie ma, choćby pośrednio, dostęp do
odpowiedzi. Daje fantastyczne wyniki, które nic nie znaczą.

U nas to bardzo realne zagrożenie, bo **10 powtórzeń tego samego stanu jest prawie identycznych** (wykonano je
w ciągu minuty). Gdyby jedno powtórzenie trafiło do treningu, a drugie, prawie takie samo, do testu, model
„zdałby egzamin” z pytań, które już widział. Dlatego nigdy nie dzielimy danych losowo po wierszach.

Przykład przecieku, który znaleźliśmy i usunęliśmy: cecha `Pdir` z załącznika miała opisywać, czy ciśnienie
rośnie, czy maleje. W kodzie z pierwszego semestru liczono ją z posortowanych etykiet ciśnienia, czyli
z odpowiedzi. Usunęliśmy ją.

### 8.4. Walidacja krzyżowa i foldy

Jeden podział na trening i test to trochę loteria: może akurat test był łatwy. Dlatego robimy **walidację
krzyżową**: dzielimy dane na kilka części i po kolei każda część jest testem, a reszta treningiem. Każdy
taki podział to **fold**. Wynik końcowy to średnia ze wszystkich foldów.

Kluczowe pytanie brzmi: **co trafia razem do testu?** To definiuje, co sprawdzamy. Używaliśmy pięciu
schematów:

| schemat | test w jednym foldzie | foldów | co sprawdza |
|---|---|---|---|
| **leave-one-condition-out** (LOCO) | wszystkie powtórzenia jednego stanu (T, p) | 119 | czy model „uzupełnia luki” między znanymi stanami (najłatwiejszy) |
| **leave-one-temperature-out** (LOTO) | cała jedna temperatura | 9 | czy model radzi sobie z zupełnie nową temperaturą |
| **leave-one-series-out** (LOSO) | cała jedna seria | 9 | czy model radzi sobie z zupełnie nowym dniem pomiarów |
| **leave-one-pressure-out** (LOPO) | jedno ciśnienie we wszystkich temperaturach | 14 | czy model radzi sobie z nowym ciśnieniem |
| **blok** | cały „prostokąt” stanów, np. wysoka temperatura i wysokie ciśnienie | 4 | czy model wypełni dziurę w danych |

Uwaga: u nas **jedna seria = jedna temperatura = jeden dzień**, więc LOSO i LOTO dają dokładnie te same foldy.
Program wypisuje o tym ostrzeżenie.

„Leave-one-X-out” znaczy dosłownie „zostaw jedno X na zewnątrz”: w każdym foldzie jedno X jest testem.

### 8.5. Hiperparametry i walidacja zagnieżdżona

Niektóre modele mają „pokrętła”, które ustawia się przed nauką, np. jak mocno model ma się pilnować przed
przesadnym dopasowaniem. To **hiperparametry**. Wybiera się je, próbując wielu ustawień (tzw. *grid search*,
przeszukiwanie siatki) i sprawdzając, które działa najlepiej.

Pułapka: jeśli wybierasz pokrętła, patrząc na wynik testu, to znowu ściągasz. Dlatego robimy **walidację
zagnieżdżoną** (*nested CV*): wewnątrz części treningowej każdego folda robimy jeszcze jedną, małą walidację
krzyżową tylko do wyboru pokręteł. Test zewnętrzny jest dotykany dopiero na samym końcu, raz.

Pokrętła wybieramy tak, żeby minimalizować wspólny błąd temperatury i ciśnienia, każdy podzielony przez typowy
rozrzut tej wielkości (żeby stopnie i megapaskale „ważyły” tyle samo):

```
S = 0,5 · (błąd T / rozrzut T) + 0,5 · (błąd p / rozrzut p)
```

### 8.6. Jak mierzymy błąd

| miara | po ludzku |
|---|---|
| **MAE** | średni błąd bez znaku: „o ile średnio się myli” |
| **RMSE** | podobnie, ale duże pomyłki karze mocniej. **Główna miara w projekcie.** |
| **MSE** | RMSE do kwadratu (wymagane w tabeli końcowej) |
| **MaxAE** | największa pojedyncza pomyłka |
| **bias** | średni błąd ze znakiem: czy model systematycznie zawyża (plus) albo zaniża (minus) |
| **R²** | jaka część zmienności jest wyjaśniona (1 = idealnie) |

Jednostki: błąd ciśnienia w MPa, temperatury w °C. Dla skali: RMSE ciśnienia 0,06 MPa przy zakresie 0–10 MPa
to ok. 0,6 % zakresu.

**Zysk G** (z załącznika): o ile procent model zmniejsza RMSE względem modelu odniesienia.
`G = (RMSE_odniesienia − RMSE_modelu) / RMSE_odniesienia · 100 %`. Dodatni = lepiej.

### 8.7. Czy różnica jest prawdziwa, czy przypadkowa (testy statystyczne)

Jeśli model A ma błąd 0,061, a model B 0,063, czy A jest lepszy, czy to przypadek? Używaliśmy **testu
Wilcoxona**: porównuje modele fold po foldzie i mówi, czy jeden wygrywa na tyle konsekwentnie, że trudno to
zrzucić na przypadek. Wynik to **p-value**; zwykle poniżej 0,05 uznaje się różnicę za „istotną”.

Pułapka, którą znaleźliśmy: przy 8 foldach najmniejsze możliwe p-value to 0,0078. Dlatego w semestrze 1
prawie każda para dawała dokładnie 0,0078. To nie był błąd, tylko sufit tego testu przy tak małej liczbie
foldów.

---

## 9. Wszystkie modele, których używaliśmy

Modele dzielą się na trzy grupy: fizyczne (wzór z artykułu), proste statystyczne (linie i wielomiany)
i elastyczne „czarne skrzynki”.

### 9.1. Modele fizyczne: ten sam wzór, inna kalibracja

Wszystkie trzy używają wzoru z punktu 3.4. Różnią się **tylko tym, skąd biorą liczby A, B, C**.

**AN-BL** (analityczny baseline, „jak w artykule”). Kalibracja **sekwencyjna**, w dwóch krokach:
1. A i B (czułość na temperaturę) z pomiarów przy 0 MPa we wszystkich temperaturach,
2. C (czułość na ciśnienie) z pomiarów w jednej temperaturze, pokojowej (ΔT = 0).

Wykorzystuje tylko ok. 15 % danych. Ma też wadę praktyczną: jeśli w treningu nie ma serii ΔT = 0 albo
pomiarów przy 0 MPa, **nie da się go skalibrować**. Wtedy w wynikach ma status **N/A** (*not identifiable*,
„nie da się wyznaczyć”).

**AN-BL-NEAREST**. To samo co AN-BL, ale z planem awaryjnym: gdy brakuje serii ΔT = 0, bierze C z najbliższej
dostępnej temperatury, a gdy brakuje pomiarów przy 0 MPa, bierze A i B z najbliższego dostępnego ciśnienia.
Gdy wszystkie dane są, jest identyczny z AN-BL.

**AN-JOINT** (wspólny). **Ta sama fizyka**, ale wszystkie liczby A, B, C dopasowane **naraz**, na wszystkich
pomiarach, w których temperatura i ciśnienie zmieniają się razem. Wystarczą mu 3 różne stany, więc nigdy nie
jest N/A.

### 9.2. Modele proste (regresja)

**Regresja liniowa** to najprostszy model ML: przewidywanie to suma cech pomnożonych przez wagi, które program
dobiera tak, żeby błąd był najmniejszy. Po ludzku: „dopasuj prostą (albo płaszczyznę) do punktów”.

- **CD-LIN**: regresja liniowa na **m i d** (stąd „CD”, *common/differential*). Zaproponowana przez
  prowadzącego. Bardzo interpretowalna: waga przy d mówi, ile MPa na GHz różnicy.
- **CD-POLY**: to samo, ale z dodatkowymi cechami m², d², m·d, czyli z możliwością lekkiej krzywizny.
  Używa **regularyzacji Ridge**: kary za zbyt duże wagi, która chroni przed dopasowaniem się do szumu.
- **MO-LR**: regresja liniowa na wszystkich cechach (8 sztuk), „wielowyjściowa”, bo przewiduje T i p naraz.
- **POLY2-RIDGE**: wielomian 2. stopnia na wszystkich cechach plus Ridge. Ma dużo wag (92).

### 9.3. Modele elastyczne

- **SVR-RBF** (*Support Vector Regression* z jądrem RBF): model, który potrafi dopasować krzywe dowolnego
  kształtu. Działa przez „podobieństwo do znanych przykładów”, więc dobrze interpoluje, ale **źle przewiduje
  poza obszarem, który widział** (ekstrapolacja).
- **NYSTROEM-SVR**: przybliżona, szybsza wersja SVR, wymagana przez załącznik („skalowalność”). Zamiast pełnego
  porównywania każdego przykładu z każdym używa kilkuset reprezentantów.
- **RF** (*Random Forest*, las losowy): wiele drzew decyzyjnych („jeśli X > 3 i Y < 5, to…”), które głosują.
  Drzewa nie umieją przewidzieć wartości spoza zakresu treningu, więc u nas wypadały fatalnie.
- W semestrze 1 testowano też XGBoost, GBR, HGBR, GPR, KRR, MLP (sieć neuronowa). Wszystkie drzewiaste były
  bardzo słabe. Prowadzący poprosił, żeby ich nie rozwijać, więc w semestrze 2 je usunęliśmy.

### 9.4. Modele hybrydowe (fizyka + poprawka)

Prowadzący proponował model **PHYS-RES**: „fizyka, a jej pozostałe błędy poprawia prosty model ML”.
Zrobiliśmy dwa takie:

- **HYB-JOINT-RIDGE**: najpierw AN-JOINT daje przewidywanie, potem regresja Ridge uczy się, o ile AN-JOINT
  się myli, na podstawie cech, których fizyka nie używa (d, std, IQR). Pokrętło Ridge pozwala nawet wybrać
  „prawie samą fizykę”, jeśli poprawka nic nie daje.
- **HYB-JOINT-GP**: to samo, ale poprawkę robi **proces gaussowski** (GP), model, który daleko od znanych
  danych sam „wygasza” poprawkę do zera. Pomysł: w nowej temperaturze wracamy do bezpiecznej fizyki.

Analogia: fizyka to doświadczony kierowca, a model ML to nawigacja, która podpowiada drobne korekty. Na znanych
drogach nawigacja pomaga, na nieznanych kierowca jedzie po swojemu.

### 9.5. Liczba parametrów

Parametr to jedna liczba, którą model dopasowuje do danych. Im więcej, tym model bardziej elastyczny, ale też
tym łatwiej dopasowuje się do szumu i tym więcej danych potrzebuje.

| model | parametrów |
|---|---|
| AN-BL, AN-BL-NEAREST, AN-JOINT, CD-LIN | 6 |
| CD-POLY | 14 |
| MO-LR | 18 |
| HYB-JOINT-RIDGE | 22 |
| POLY2-RIDGE | 92 |
| NYSTROEM-SVR | ok. 1000 |
| SVR-RBF, HYB-JOINT-GP | ok. 1700–2300 (rośnie z danymi) |

---

## 10. Semestr 1: co zrobiliśmy i co poszło nie tak

### 10.1. Co zrobiliśmy

Zgodnie z instrukcją „Projekt 3” i załącznikiem:

1. Naprawa zamienionych kanałów i korekta etykiet 11/0,01 MPa.
2. Inwentaryzacja, pary X/Y, ROI, czyszczenie, cechy.
3. **Analiza danych (EDA**, *exploratory data analysis*, czyli oglądanie danych na wykresach): rozkłady
   temperatur i ciśnień, wykresy sygnału w funkcji temperatury i ciśnienia, macierz korelacji.
4. Model AN-BL i kilkanaście modeli ML w schemacie leave-one-temperature-out.
5. Testy Wilcoxona, zysk G, cztery ablacje (eksperymenty „co jeśli usuniemy element”), analiza dryftu
   zero_end i wskaźnik Residual Drift.

### 10.2. Co wyszło

- **Ciśnienie:** najprostszy model, regresja liniowa MO-LR, był najlepszy, ok. **47 % lepszy** od AN-BL.
- **Temperatura:** AN-BL nie dał się pobić.
- Złożone modele (lasy, boosting) były wyraźnie gorsze.
- Oba kanały są niezbędne: model z jednym kanałem mylił się w ciśnieniu o 2,5–2,7 MPa zamiast 0,06.

### 10.3. Problemy, które zauważył prowadzący

- Te same modele miały w różnych tabelach różne RMSE. Liczby pochodziły z dwóch uruchomień z różnymi
  ustawieniami i były **przepisywane ręcznie**, z literówkami.
- R² wszędzie miało odchylenie „(0,000)”, co było artefaktem sposobu liczenia.
- Fold ΔT = 0 sprawiał kłopot: AN-BL nie miał danych do kalibracji, a w kodzie po cichu używał współczynników
  wyznaczonych wcześniej na **całym** zbiorze, czyli z przeciekiem.
- Najlepszy model był zwykłą regresją liniową, więc samo porównanie wielu modeli to za mało na publikację.

---

## 11. Mail od prowadzącego: plan na semestr 2

Prowadzący zaproponował przygotowanie **artykułu naukowego**. Zauważył, że wynik dla ciśnienia jest obiecujący,
ale „porównaliśmy dużo modeli i wygrała prosta linia” to za mało. Zamiast dokładać algorytmy, kazał
**zrozumieć, dlaczego** coś działa, i to rzetelnie zweryfikować, korzystając tylko z istniejących danych.

Najkrócej, 10 zadań:

| nr | zadanie | pytanie, na które odpowiada |
|---|---|---|
| 1 | odtworzenie pipeline'u | czy nasze liczby są w ogóle wiarygodne i powtarzalne? |
| 2 | pochodzenie etykiety temperatury | czy temperatura w danych to niezależny pomiar? |
| 3 | modele na m i d | czy suma i różnica kanałów wystarczą? |
| 4 | kalibracja sekwencyjna vs wspólna | czy poprawa to zasługa ML, czy sposobu kalibracji? |
| 5 | walidacja między seriami | czy wynik trzyma się na zupełnie nowych pomiarach? |
| 6 | mniej punktów kalibracyjnych | ile pomiarów naprawdę trzeba wykonać? |
| 7 | analiza przestrzenna | jak dokładność zależy od długości uśrednianego odcinka? |
| 8 | dryft zero_end | czy czujnik wraca do zera po cyklu ciśnienia? |
| 9 | niepewność | jak pewne są nasze liczby i jakie przedziały daje model? |
| 10 | tabela końcowa | jak wszystkie modele wypadają we wszystkich kryteriach? |

Najbardziej wartościowy wynik, jaki prowadzący opisał: *wspólna, fizycznie uwarunkowana kalibracja dwóch
kanałów poprawia rozdzielenie temperatury i ciśnienia, trzyma się dla nowych serii i pozwala ograniczyć liczbę
punktów kalibracyjnych.* Spoiler: **dokładnie to wyszło.**

(W kodzie i w `docs/` numeracja zadań jest czasem przesunięta o jeden, bo pracowaliśmy z wersją listy
z 11 punktami. Tutaj trzymamy się numerów z maila.)

---

## 12. Semestr 2: każde zadanie po kolei

Praca szła na kolejnych gałęziach repozytorium (od `sem2_test`, przez `AN-BL-NEAREST_fix`, `Interpolacja_test`,
do `final_comparison`). Wyniki są w `Output_files/runs/`, każdy run w osobnym katalogu z datą.

### 12.1. Zadanie 1: porządki i powtarzalność wyników

**Problem:** wyniki z semestru 1 nie dały się wiarygodnie odtworzyć.

**Co zrobiliśmy:**
- Przepisaliśmy całość na jeden **pipeline** (ciąg kroków, który od surowych plików do tabel robi wszystko
  sam). Eksperyment opisuje się plikiem konfiguracyjnym JSON w `configs/` i uruchamia jednym poleceniem.
- Każde uruchomienie zapisuje się w osobnym katalogu z kompletem tabel (w formatach `.csv`, `.md`, `.tex`),
  wykresami, pełną konfiguracją, numerem wersji kodu i wersjami bibliotek. **Nic nie jest przepisywane ręcznie.**
- Usunęliśmy przecieki: zakodowane współczynniki AN-BL (teraz jest uczciwe N/A), cechę `Pdir`, a dryft liczymy
  z przewidywań modeli, które danej serii nie widziały.
- R² liczymy tylko tam, gdzie ma sens (w foldzie z jedną temperaturą R² dla temperatury jest bez sensu), plus
  osobna tabela R² dla wszystkich przewidywań razem.
- Pokazujemy fold ΔT = 0, zamiast go ukrywać.

**Wynik:** odtworzyliśmy liczby z raportu co do trzeciego miejsca po przecinku i wyjaśniliśmy każdą rozbieżność.
Okazało się też, że ukrywanie folda ΔT = 0 maskowało ważną rzecz: **modele elastyczne fatalnie ekstrapolują**.
W tym foldzie (najbliższa znana temperatura to 16,2 °C, trzeba „zgadnąć” 0 °C) błąd temperatury wynosił:

| model | błąd T w foldzie ΔT = 0 |
|---|---|
| AN-JOINT | **0,11 °C** |
| AN-BL-NEAREST | 0,29 °C |
| MO-LR | 0,57 °C |
| SVR-RBF | 4,4 °C |
| RF | 16,2 °C |

Model fizyczny „wie”, że przy zerowej temperaturze i ciśnieniu sygnał wynosi zero, i zna kształt krzywej.
Modele ML tej wiedzy nie mają.

### 12.2. Zadanie 2: skąd się wzięła temperatura

Opisane w rozdziale 5. Krótko: dT jest najpewniej wyliczona z sygnału, więc wyniki temperatury są optymistyczne
i nie dziwi, że ML nie dogania fizyki. Ciśnienie jest niezależne i wiarygodne.

### 12.3. Zadania 3 i 4: m i d oraz kalibracja sekwencyjna vs wspólna

To serce projektu.

**Pytanie:** w semestrze 1 regresja liniowa pobiła model fizyczny w ciśnieniu. Czy to dlatego, że ML jest
mądrzejsze, czy dlatego, że **dostało inne dane do nauki**? AN-BL uczył się tylko na ok. 15 % danych
(osobne serie kalibracyjne), a modele ML na wszystkich pomiarach z mieszanymi temperaturami i ciśnieniami.
To nie było uczciwe porównanie.

**Co zrobiliśmy:** dodaliśmy AN-JOINT (ta sama fizyka, wszystkie dane), CD-LIN i CD-POLY (m i d) oraz hybrydy.
Wszystkie modele w danym wariancie dostają **dokładnie te same dane treningowe**.

**Wynik** (leave-one-condition-out, 119 foldów, RMSE):

| model | ciśnienie [MPa] | temperatura [°C] |
|---|---|---|
| AN-BL (fizyka, kalibracja sekwencyjna) | 0,113 | 0,102 |
| **AN-JOINT (ta sama fizyka, kalibracja wspólna)** | **0,061** | **0,097** |
| CD-LIN (m, d) | 0,060 | 0,130 |
| CD-POLY | 0,060 | 0,100 |
| MO-LR | 0,057 | 0,107 |
| POLY2-RIDGE | 0,062 | 0,089 |
| HYB-JOINT-RIDGE | 0,056 | 0,095 |
| HYB-JOINT-GP | 0,060 | 0,087 |

**Najważniejszy wniosek całego projektu:** sama zmiana sposobu kalibracji fizycznego modelu, bez żadnego ML,
zmniejsza błąd ciśnienia **prawie o połowę** (0,113 → 0,061 MPa). Wszystkie modele ML lądują w tym samym
miejscu co AN-JOINT. **Przewaga regresji liniowej z semestru 1 wynikała z kalibracji wspólnej, a nie z ML.**

**Dlaczego tak jest (fizyczne źródło poprawy):** czułość na ciśnienie lekko zależy od temperatury (zjawisko
**czułości skrośnej**). Policzyliśmy ją osobno dla każdej serii:

| ΔT [°C] | 0 | 16,2 | 20,5 | 24,7 | 27,4 | 33 | 37,5 | 41,8 | 45,7 |
|---|---|---|---|---|---|---|---|---|---|
| czułość różnicowa C_X − C_Y [GHz/MPa] | **2,693** | 2,714 | 2,661 | 2,647 | 2,621 | 2,640 | 2,639 | 2,636 | 2,647 |

AN-BL bierze czułość ciśnieniową tylko z serii ΔT = 0, gdzie jest ona o ok. 2 % większa niż w innych
temperaturach. W wyższych temperaturach przecenia więc czułość i **systematycznie zaniża ciśnienie**, tym
bardziej, im wyższe ciśnienie (bias ok. −0,10 MPa). AN-JOINT uśrednia czułość po wszystkich temperaturach
i jego bias jest praktycznie zerowy.

Analogia: kalibrujesz wagę kuchenną, kładąc odważniki tylko w zimnej kuchni rano. Waga potem trochę inaczej
działa w ciepłej kuchni po południu i lekko zaniża. Gdybyś kalibrował o różnych porach, waga byłaby dokładna
cały dzień.

Dla temperatury różnice są małe, bo A i B obie wersje wyznaczają ze wszystkich temperatur.

**Co z m i d:** CD-LIN jest tak samo dobry w ciśnieniu jak AN-JOINT (bo d jest prawie czystym manometrem), ale
gorszy w temperaturze. Fizyka „wie” o krzywiźnie (ΔT²), a prosta linia na m nie. CD-POLY tę krzywiznę ma
i wraca do poziomu AN-JOINT.

### 12.4. Zadanie 5: walidacja między seriami i inne trudne testy

**Wyniki RMSE w czterech schematach** (ciśnienie MPa / temperatura °C; w nawiasie liczba foldów, gdy model był
częściowo N/A):

| model | LOCO (119) | LOTO = LOSO (9) | LOPO (14) | blok (4) |
|---|---|---|---|---|
| AN-BL | 0,113 / 0,102 | 0,142 / 0,140 (8) | 0,125 / 0,131 (13) | 0,144 / 0,117 |
| AN-BL-NEAREST | 0,113 / 0,102 | 0,147 / 0,157 | 0,121 / 0,130 | 0,144 / 0,117 |
| **AN-JOINT** | 0,061 / 0,097 | **0,082 / 0,144** | 0,075 / 0,120 | 0,068 / 0,119 |
| CD-LIN | 0,060 / 0,130 | 0,082 / 0,202 | 0,074 / 0,158 | 0,065 / 0,156 |
| CD-POLY | 0,060 / 0,100 | 0,110 / 0,229 | 0,075 / 0,120 | – |
| MO-LR | 0,057 / 0,107 | 0,077 / 0,196 | 0,071 / 0,126 | 0,061 / 0,123 |
| POLY2-RIDGE | 0,062 / 0,089 | 0,117 / 0,170 | 0,074 / 0,105 | 0,079 / 0,090 |
| SVR-RBF | 0,059 / 0,089 | 0,196 / **0,825** | 0,086 / 0,117 | – |
| HYB-JOINT-RIDGE | 0,056 / 0,095 | 0,083 / 0,153 | 0,071 / 0,116 | 0,062 / 0,119 |
| HYB-JOINT-GP | 0,060 / 0,087 | 0,082 / 0,164 | 0,082 / 0,103 | 0,073 / 0,120 |

Jak to czytać:

- **Przewaga kalibracji wspólnej nad sekwencyjną utrzymuje się w każdym schemacie**, także na zupełnie nowych
  seriach (0,082 vs 0,142 MPa). To był jeden z warunków prowadzącego na wynik „do publikacji”.
- **Im trudniejszy test, tym większy błąd**, ale modele z fizyką tracą najmniej. Najtrudniejszy jest LOTO,
  bo to nowa temperatura i nowy dzień pomiaru jednocześnie.
- **SVR świetnie interpoluje (LOCO), ale się rozsypuje na nowej temperaturze** (0,83 °C). Typowe zachowanie
  modelu, który „zapamiętuje podobne przykłady” zamiast rozumieć zależność.
- Liczb z różnych kolumn nie porównuje się wprost: inne foldy, inny skład testu. Porównuje się modele
  w obrębie jednej kolumny.
- AN-BL jest N/A dokładnie tam, gdzie test zabiera jego specjalne dane kalibracyjne (fold ΔT = 0 w LOTO, fold
  0 MPa w LOPO). To realna wada kalibracji sekwencyjnej: wymaga dwóch specjalnych serii.

Hybrydy powstały na gałęzi `Interpolacja_test` jako odpowiedź na pytanie, czy da się mieć jednocześnie dobrą
interpolację (zaleta ML) i bezpieczną ekstrapolację (zaleta fizyki). Wyszło umiarkowanie: HYB-JOINT-RIDGE
jest przez cały czas na poziomie AN-JOINT, minimalnie lepszy w ciśnieniu. Hybrydy nie psują fizyki, ale też
jej istotnie nie poprawiają.

### 12.5. Zadanie 6: ile punktów kalibracyjnych naprawdę trzeba

**Pytanie:** kalibracja jest droga. Każda nowa temperatura to długie czekanie na stabilizację. Czy da się
skalibrować czujnik na dużo mniejszej liczbie stanów i nie stracić dokładności?

**Co zrobiliśmy:** w każdym foldzie (LOTO bez ΔT = 0, 8 foldów) z ok. 106 stanów treningowych wybieraliśmy
tylko część: 75 %, 50 %, 33 %, 25 %, a potem 20, 16, 12, 9, 6, 4, 3 stany. Model uczył się tylko na nich,
a test zawsze był pełny. Sprawdziliśmy sześć sposobów wybierania stanów
(plan D-optymalny w dwóch wersjach):

| sposób | po ludzku |
|---|---|
| losowy warstwowy | losowo, ale pilnując, żeby każda temperatura i każde ciśnienie były równo reprezentowane (20 powtórzeń losowania) |
| regularna siatka | równo rozłożone temperatury × równo rozłożone ciśnienia |
| min / max / środek | narożniki i środek obszaru |
| maximin | punkty możliwie daleko od siebie, „równomiernie pokrywające” obszar |
| D-optymalny | punkty wybrane matematycznie tak, żeby dawały najwięcej informacji o współczynnikach danego modelu |

**Wynik** (minimalna liczba stanów, przy której błąd rośnie najwyżej o 10 % / 20 % względem pełnej kalibracji):

| model | najlepszy sposób | ≤ 10 % | ≤ 20 % |
|---|---|---|---|
| **AN-JOINT** | D-optymalny | **4** | **4** |
| CD-LIN | D-optymalny | 12 | 4 |
| MO-LR | D-optymalny | 12 | 12 |
| CD-POLY | losowy warstwowy | 35 | 16 |
| POLY2-RIDGE | losowy warstwowy | ok. 79 | ok. 52 |
| SVR-RBF | D-optymalny (kwadratowy) | 35 | 35 |

**AN-JOINT skalibrowany na zaledwie 4 stanach** (3 temperatury, ciśnienia 0 i 10 MPa) ma błąd 0,083 MPa /
0,153 °C, czyli tylko +7 % / +3 % względem kalibracji na ok. 106 stanach. To **ok. 25 razy mniej pomiarów**.
Prowadzący prosił o redukcję o 30–50 %; wyszło znacznie więcej.

Dlaczego: model fizyczny ma tylko 6 liczb do wyznaczenia i z góry „wie”, że zależność od ciśnienia to prosta,
a od temperatury lekko wygięta krzywa. Wystarczy mu kilka dobrze wybranych punktów, żeby te liczby ustalić.
Modele ML muszą kształt zależności odkryć same, więc potrzebują dużo więcej danych. Poniżej ok. 10 stanów ich
błąd rośnie dziesięciokrotnie.

**Sposób wyboru ma znaczenie.** Plan D-optymalny wybiera skrajne ciśnienia (0 i 10 MPa) i rozłożone
temperatury, czyli dokładnie to, czego potrzebuje model liniowy w ciśnieniu i kwadratowy w temperaturze.
„Równomierne pokrycie” (maximin, siatka) wypada gorzej: rozkłada punkty wszędzie, a nie tam, gdzie są
najbardziej informacyjne.

Wynik progu 5 % traktujemy ostrożnie: 5 % to ok. 0,004 MPa, czyli mniej niż przypadkowe różnice między foldami.

### 12.6. Zadanie 7: przestrzenny charakter pomiaru

**Pytanie:** do tej pory z 3,5 m włókna liczyliśmy jedną średnią. A przecież urządzenie mierzy co milimetr.
Ile dokładności tracimy, jeśli uśredniamy krótsze odcinki, czyli mierzymy „gęściej” wzdłuż włókna?

**Co zrobiliśmy:** podzieliliśmy ROI na niezachodzące na siebie okna o długości L = 1, 2, 5, 10, 25, 50,
100 cm oraz pełne ROI (350 cm). W każdym oknie policzyliśmy cechy i przewidywaliśmy T i p. Kalibracja była
w dwóch trybach:
- **globalna**: jeden zestaw współczynników dla całego włókna,
- **lokalna**: osobne współczynniki dla każdego okna.

**Wyniki** (AN-JOINT, LOTO bez ΔT = 0, ciśnienie MPa / temperatura °C):

| długość okna L | kalibracja lokalna | kalibracja globalna |
|---|---|---|
| 1 cm | 0,147 / 0,191 | 0,455 / 0,365 |
| 5 cm | 0,124 / 0,177 | 0,397 / 0,327 |
| 10 cm | 0,102 / 0,167 | 0,261 / 0,245 |
| **25 cm** | **0,090 / 0,162** | 0,154 / 0,200 |
| 50 cm | 0,085 / 0,159 | 0,117 / 0,179 |
| 100 cm | 0,081 / 0,157 | 0,082 / 0,174 |
| pełne ROI | 0,078 / 0,148 | to samo |

Odpowiedzi na pytania prowadzącego:

- **Czy kalibracja lokalna jest lepsza?** Tak, wyraźnie dla okien krótszych niż 1 m. Przy 5 cm błąd ciśnienia
  spada 3 razy.
- **Czy czułości są jednakowe wzdłuż włókna?** Temperaturowe praktycznie tak (różnice ok. 0,5 %). Ciśnieniowe
  nie: czułość kanału Y ma profil w kształcie litery **U**, ok. −1,89 na brzegach i −1,97 GHz/MPa w środku
  ROI. To nie jest szum (rozrzut 11 razy większy niż niepewność dopasowania). Dlatego jedna globalna kalibracja
  nie pasuje do krótkich odcinków.
- **Czy są fragmenty, które psują wyniki?** Tak, głównie brzegi ROI (8,53–8,55 m i 11,95–12,0 m), gdzie włókno
  wychodzi z komory. Rekomendacja: zawęzić ROI do ok. 8,6–11,9 m.
- **Jaka jest minimalna długość odcinka?** Z kalibracją lokalną **25 cm** daje błąd ≤ 0,1 MPa i ≤ 0,2 °C.
  To **14 niezależnych punktów pomiarowych na 3,5 m** zamiast jednego.
- **Kompromis rozdzielczość–dokładność:** skracając okno 350 razy, błąd rośnie tylko ok. 2 razy. Gdyby błąd był
  czystym szumem, rósłby ok. 19 razy. To znaczy, że dominuje błąd wspólny dla całego włókna (powtarzalność
  stanu, dokładność etykiet), a nie lokalny szum.

**Dodatkowy eksperyment (`run_roi`):** sprawdziliśmy też, czy okna mogą służyć jako dodatkowe przykłady do
nauki (jeden pomiar = do 350 wierszy zamiast jednego). **Nie pomaga.** Przewidywanie złożone z okien jednej
próbki daje dla AN-JOINT ok. 0,078 MPa, tyle samo co pełne ROI. Okna jednej próbki niosą prawie tę samą
informację, więc „więcej wierszy” to nie „więcej danych”.

### 12.7. Zadanie 8: powtarzalność i dryft zero_end

**Pytanie:** po pełnym cyklu ciśnienia (do 10 MPa i z powrotem) czujnik przy 0 MPa powinien pokazać to samo co
na początku. Czy pokazuje?

**Co zrobiliśmy:** dla każdej serii z parą `zero_start` / `zero_end` (6 serii) policzyliśmy różnice:

```
ΔX0 = X na końcu − X na początku         Δm0 = (ΔX0 + ΔY0) / 2   (zmiana składowej wspólnej)
ΔY0 = Y na końcu − Y na początku         Δd0 = ΔX0 − ΔY0         (zmiana składowej różnicowej)
```

i przeliczyliśmy je na „pozorną” zmianę temperatury i ciśnienia. Pomiary `zero_end` nigdy nie trafiały do
nauki modeli głównych.

**Wyniki:**

| seria | ΔT | Δm0 [GHz] | Δd0 [GHz] | pozorna zmiana T [°C] | pozorna zmiana p [MPa] |
|---|---|---|---|---|---|
| 15 | 0 | −0,280 | +0,007 | +0,20 | +0,004 |
| 2 | 16,2 | −0,854 | +0,056 | **+0,59** | +0,024 |
| 21 | 33 | +0,398 | −0,019 | −0,27 | −0,009 |
| 25 | 37,5 | −0,445 | +0,043 | +0,30 | +0,018 |
| 26 | 41,8 | +0,001 | +0,001 | 0,00 | +0,001 |
| 27 | 45,7 | +0,115 | −0,018 | −0,08 | −0,007 |

Odpowiedzi:

1. **Dryft jest w składowej wspólnej**, ok. 8 razy większy niż w różnicowej. Wygląda więc jak zmiana
   temperatury, nie ciśnienia.
2. **Od temperatury nie zależy** w widoczny sposób (przy 6 seriach nic się nie da wykazać statystycznie).
3. **Od maksymalnego ciśnienia nie da się sprawdzić**, bo każda seria dochodziła do 10 MPa. Ale widać coś
   innego: w seriach, gdzie zero_end mierzono tuż po zrzuceniu ciśnienia z 10 MPa, błąd temperatury skacze
   dopiero w tym momencie (o +0,41 i −0,33 °C). W seriach z łagodnym zejściem skoku prawie nie ma.
4. **Wpływa na temperaturę dużo bardziej niż na ciśnienie.** Pozorna zmiana temperatury jest porównywalna
   z błędem modelu, a ciśnienia stanowi tylko 15–20 % błędu modelu.
5. **Czy da się z tego zrobić wskaźnik ostrzegawczy?** Zaproponowaliśmy wskaźnik Q (dryft podzielony przez
   typowy błąd modelu) i **sprawdziliśmy go uczciwie: nie działa.** Q nie mówi, w której serii model się
   bardziej myli, a korekta przewidywań o dryft pogarsza wyniki. Ten negatywny wynik też jest wartościowy.

Ostrożność, o którą prosił prowadzący: **nie nazywamy tego histerezą mechaniczną.** Zmiana może wynikać
z niepełnego powrotu temperatury, zmiany polaryzacji albo dryftu urządzenia. Do rozstrzygnięcia trzeba by
serii z różnymi maksymalnymi ciśnieniami.

Dodatkowo raportujemy **Residual Drift** (RD) z załącznika: odległość przewidywania dla `zero_end` od
prawdziwego stanu (T początkowa, 0 MPa). Mniejsze = czujnik lepiej wraca do zera.

### 12.8. Zadanie 9: niepewność wyników

Samo „błąd wynosi 0,061 MPa” nie mówi, jak bardzo ufać tej liczbie. Zrobiliśmy dwie rzeczy.

#### Bootstrap: jak bardzo wynik zależy od tego, jakie dane akurat mieliśmy

**Bootstrap** to sztuczka statystyczna: udajemy, że mamy trochę inne dane, losując je ze zwracaniem z tych,
które mamy (niektóre przykłady wejdą dwa razy, inne wcale), i powtarzamy całą naukę i test od nowa. Robimy to
50 razy i patrzymy, jak bardzo wyniki skaczą. Losujemy całe stany (wszystkie 10 powtórzeń razem), a nie
pojedyncze wiersze, bo powtórzenia są prawie identyczne.

Wynik to **mediana i przedział 95 %**: zakres, w którym z dużą pewnością leży prawdziwy błąd.

Najważniejsze wyniki (LOCO, porównanie z AN-JOINT; ujemna różnica = model lepszy od AN-JOINT):

| model | RMSE ciśnienia [MPa] | różnica względem AN-JOINT | w ilu % losowań lepszy |
|---|---|---|---|
| AN-BL | 0,120 [0,101; 0,153] | **+0,059 [+0,043; +0,094]** | 0 % |
| AN-JOINT | 0,061 [0,053; 0,073] | – | – |
| CD-LIN | 0,061 [0,052; 0,071] | −0,001 [−0,003; +0,002] | 66 % |
| MO-LR | 0,058 [0,050; 0,067] | −0,003 [−0,009; +0,002] | 80 % |
| HYB-JOINT-RIDGE | 0,057 [0,049; 0,067] | −0,004 [−0,007; 0,000] | 96 % |
| SVR-RBF | 0,063 [0,052; 0,084] | +0,003 [−0,006; +0,017] | 28 % |

Jak to czytać:
- **AN-BL jest gorszy od AN-JOINT w 100 % losowań**, a cały przedział różnicy leży powyżej zera. Przewaga
  kalibracji wspólnej jest pewna.
- Dla modeli ML przedział różnicy obejmuje zero (albo prawie), czyli **różnice między nimi a AN-JOINT są
  w granicach niepewności**. Nie da się uczciwie powiedzieć, że któryś jest lepszy.
- Przedziały dla współczynników modeli (np. ile MPa na GHz w CD-LIN) są w
  `uncertainty_coefficients.md`. Dla czułości B i C są wąskie (np. C_Y w AN-JOINT: od −1,945 do −1,922 GHz/MPa).
  Mały współczynnik krzywizny A jest wyznaczony słabiej, zwłaszcza w AN-BL.
- **Uwaga na HYB-JOINT-GP:** w bootstrapie jego błąd ciśnienia wyskakuje do 0,26 MPa, choć w zwykłej walidacji
  to 0,06. Najpewniej proces gaussowski źle znosi powielone przez losowanie, identyczne przykłady. Tego wyniku
  nie należy traktować jako miary jakości samego modelu, tylko jako sygnał, że GP jest niestabilny.

#### Predykcja konforemna: przedziały dla pojedynczego przewidywania

Druga sprawa: model nie powinien mówić tylko „ciśnienie = 5,03 MPa”, ale „ciśnienie = 5,03 ± 0,12 MPa”.
**Predykcja konforemna** to metoda, która z przeszłych błędów modelu na danych, których nie widział, wyznacza
taki zakres „±”, żeby np. w 90 % przypadków prawda w nim leżała. Działa dla każdego modelu.

Bloki (grupy) są całe, bo dane są zależne. Wyniki:

- **LOCO (119 bloków):** dla AN-JOINT przedział 90 % to **±0,12 MPa**, a 95 % to **±0,16 MPa**. Faktyczne
  pokrycie sprawdzone uczciwie (każdy blok oceniany modelem, który go nie widział) wyszło ok. 90 % i 96 %,
  czyli zgodnie z obietnicą. Uwaga: są pojedyncze stany, w których żaden z 10 pomiarów nie trafił w przedział.
  Pokrycie jest dobre średnio, a nie w każdym stanie.
- **LOTO / LOSO (9 bloków):** przy 9 niezależnych seriach **przedziału 95 % w ogóle nie da się wyznaczyć**
  (matematycznie potrzeba co najmniej 19 bloków), a 90 % to po prostu największy zaobserwowany błąd
  (±0,40 MPa dla AN-JOINT). Prowadzący napisał „jeżeli liczba niezależnych serii będzie wystarczająca”.
  Odpowiedź: **na poziomie serii nie jest.** Potrzeba więcej serii pomiarowych.

### 12.9. Zadanie 10: tabela końcowa

Wszystko powyższe zebrane w jednej tabeli w `Output_files/runs/20261107_165004_final_comparison/` (pliki
`final_comparison.md` i krótsza `final_comparison_compact.md`). Dla każdego modelu jest: RMSE i MAE
temperatury, MSE i MAE ciśnienia, największy błąd, bias, wyniki LOSO, LOTO i LOPO, liczba parametrów, minimalna
liczba stanów kalibracyjnych, szerokość przedziałów predykcji i błąd na `zero_end`.

Skrót najważniejszych kolumn (LOCO, przedział predykcji 90 % z LOCO):

| model | RMSE p / T | LOTO p / T | parametry | min. stanów | przedział 90 % p | bias p [MPa] |
|---|---|---|---|---|---|---|
| AN-BL | 0,113 / 0,102 | 0,142 / 0,140 (8/9) | 6 | 3* | ±0,22 | **−0,101** |
| **AN-JOINT** | **0,061 / 0,097** | **0,082 / 0,144** | **6** | **4 (D-opt.)** | **±0,12** | **0,003** |
| CD-LIN | 0,060 / 0,130 | 0,082 / 0,202 | 6 | 4 (≤ 20 %) | ±0,12 | −0,001 |
| CD-POLY | 0,060 / 0,100 | 0,110 / 0,229 | 14 | 16 | ±0,12 | 0,000 |
| MO-LR | 0,057 / 0,107 | 0,077 / 0,196 | 18 | 12 | ±0,11 | −0,001 |
| POLY2-RIDGE | 0,062 / 0,089 | 0,117 / 0,170 | 92 | ok. 52 | ±0,12 | 0,002 |
| SVR-RBF | 0,059 / 0,089 | 0,196 / 0,825 | ok. 1740 | 35 | ±0,13 | −0,002 |
| HYB-JOINT-RIDGE | 0,056 / 0,095 | 0,083 / 0,153 | 22 | – | ±0,11 | −0,001 |

\* dla AN-BL to minimum teoretyczne; w praktyce wymaga dwóch specjalnych serii kalibracyjnych.

**Zwycięzca w rozumieniu prowadzącego:** AN-JOINT. Nie zawsze ma najmniejszy błąd (różnice z ML są
w granicach niepewności), ale ma tylko 6 parametrów, nie ma systematycznego błędu, najlepiej ekstrapoluje,
działa przy nowych seriach, potrzebuje 4 stanów kalibracyjnych zamiast ok. 106 i ma wąskie przedziały
predykcji. Dokładnie to prowadzący nazwał „równie wartościowym wynikiem”: prosty, interpretowalny model
jest dokładniejszy, stabilniejszy i tańszy w kalibracji niż złożone metody.

---

## 13. Wielki obraz: co z tego wszystkiego wynika

### 13.1. Najważniejsze wnioski

1. **Dwukanałowy światłowód K-SHF naprawdę rozdziela temperaturę i ciśnienie.** Bez drugiego kanału błąd
   ciśnienia rośnie z ok. 0,06 do ok. 2,7 MPa.
2. **Poprawa z semestru 1 to nie zasługa uczenia maszynowego, tylko sposobu kalibracji.** Ten sam wzór
   fizyczny, skalibrowany na wszystkich danych naraz (AN-JOINT), zmniejsza błąd ciśnienia prawie o połowę
   względem kalibracji z artykułu (0,061 vs 0,113 MPa) i usuwa systematyczne zaniżanie ciśnienia.
3. **Fizyczne źródło poprawy jest znane:** czułość ciśnieniowa lekko zależy od temperatury. Kalibracja tylko
   w jednej temperaturze przenosi błąd na wszystkie inne.
4. **Poprawa utrzymuje się na zupełnie nowych seriach i warunkach** (LOTO, LOPO, bloki) i jest statystycznie
   pewna (100 % replikacji bootstrapu).
5. **Model fizyczny potrzebuje ok. 25 razy mniej punktów kalibracyjnych** (4 zamiast ok. 106), jeśli dobrze je
   wybrać (plan D-optymalny). Modele ML potrzebują ich dziesiątki.
6. **Modele ML nie dają istotnej przewagi** nad AN-JOINT, a te elastyczne (SVR, lasy) psują się przy
   przewidywaniu poza znanym zakresem.
7. **Z 3,5 m włókna można zrobić 14 niezależnych czujników po 25 cm** (z kalibracją lokalną), z dokładnością
   ok. 0,09 MPa i 0,16 °C. Czułość ciśnieniowa nie jest jednakowa wzdłuż włókna.
8. **Czujnik dobrze wraca do zera w ciśnieniu**; „dryft” po cyklu dotyczy prawie wyłącznie składowej
   temperaturowej.
9. **Model daje wiarygodne przedziały niepewności** w schemacie LOCO (±0,12 MPa przy 90 %). Na poziomie całych
   serii danych jest za mało, żeby wyznaczyć przedział 95 %.

### 13.2. Wymagania prowadzącego na wynik „do publikacji”

| warunek z maila | spełniony? |
|---|---|
| poprawa ciśnienia utrzymuje się między seriami | **tak** (0,082 vs 0,142 MPa w LOSO/LOTO) |
| redukcja punktów kalibracyjnych o ≥ 30–50 % | **tak, z dużym zapasem** (ok. 96 %) |
| wyjaśnione fizyczne źródło poprawy | **tak** (czułość skrośna, bias AN-BL) |
| zależność dokładności od długości odcinka | **tak** (krzywa RMSE(L), 25 cm wystarcza) |
| wiarygodne przedziały predykcji | **częściowo**: tak dla LOCO, na poziomie serii za mało danych |
| zero_end jako ilościowa ocena stabilności | **tak** (parametry dryftu, RD; wskaźnik Q sprawdzony, nie działa) |

### 13.3. Ograniczenia, o których trzeba pamiętać

- **Temperatura w danych najpewniej nie jest niezależnym pomiarem** (rozdział 5). Błędy temperatury są
  optymistyczne. Ciśnienie jest wiarygodne.
- **Tylko 9 serii i każda to inny dzień.** Nie da się odróżnić „nowej temperatury” od „nowego dnia pomiaru”.
- **Pomiary X i Y są osobne** (ok. 5 s różnicy), a nie idealnie jednoczesne.
- **Wszystkie serie dochodzą do 10 MPa**, więc nie da się zbadać wpływu maksymalnego ciśnienia na dryft.
- Wyniki dotyczą tego konkretnego włókna i zestawu danych, a nie ogólnej przewagi fizyki nad ML.

---

## 14. Jak to wygląda w kodzie

### 14.1. Przepływ

```
PAKA_AI/*.txt (2540 plików)
   │  python main.py setup
   ▼
inventory.csv (1 wiersz = 1 plik)  →  paired_features.csv (1 wiersz = 1 para X/Y, cechy)
   │  python main.py <polecenie>      (czyta plik konfiguracyjny z configs/)
   ▼
podział na foldy  →  nauka i strojenie w każdym foldzie  →  raport  →  Output_files/runs/<data>_<nazwa>/
```

### 14.2. Najważniejsze pliki

| plik | co robi |
|---|---|
| `main.py` | punkt wejścia: polecenia `setup`, `run`, `run_temp`, `run_final` itd. |
| `build_df.py` | inwentaryzacja, korekta etykiet, pary X/Y, flagi ról |
| `analyze_files.py`, `utils.py` | czytanie plików, ROI, czyszczenie, cechy, wykrycie zamiany kanałów |
| `baselines/models/physical_model.py` | AN-BL, AN-BL-NEAREST, AN-JOINT i odwracanie wzoru |
| `baselines/models/hybrid.py` | modele hybrydowe |
| `pipeline/models.py` | rejestr wszystkich modeli, liczba parametrów |
| `pipeline/splits.py` | schematy walidacji (LOCO, LOTO, LOSO, LOPO, blok) |
| `pipeline/cv.py` | pętla po foldach, strojenie, przewidywania |
| `pipeline/report.py` | tabele, testy, wykresy |
| `pipeline/reduced_calibration.py`, `calibration_design.py` | zadanie 6 |
| `pipeline/spatial.py`, `roi_windows.py` | zadanie 7 |
| `pipeline/drift.py` | zadanie 8 |
| `pipeline/uncertainty.py`, `conformal.py` | zadanie 9 |
| `pipeline/final_table.py` | zadanie 10 |

### 14.3. Runy, z których pochodzą liczby w tym dokumencie

| katalog w `Output_files/runs/` | co zawiera |
|---|---|
| `20261107_165004_final_comparison` | tabela końcowa, bootstrap, predykcja konforemna (LOCO, LOSO, LOTO, LOPO) |
| `20261029_190858_hybrid_extrapolation` | wszystkie modele, w tym hybrydy, w czterech schematach |
| `20261029_171415_reduced_calibration` | zadanie 6 |
| `20261029_164146_roi_windows` | okna ROI jako dodatkowe przykłady |
| `20261029_184314_drift_zero_end` | zadanie 8 |
| `20261024_*` | wcześniejsze runy główne (LOTO, LOPO, LOCO, blok) |

Liczby z analizy przestrzennej z kalibracją lokalną i z porównania dT/Tp pochodzą z wcześniejszych runów
opisanych w `docs/pkt6_7.md` i `docs/modele_analityczne_dT_Tp.md`.

### 14.4. Inne dokumenty

Ten plik jest wersją „dla każdego”. Dokładniejsze, techniczne opisy:
- `docs/przewodnik_po_projekcie.md`: przewodnik po repozytorium i uruchamianiu,
- `docs/etap0.md`: zadanie 1, co poprawiono i dlaczego,
- `docs/modele_analityczne_dT_Tp.md`: modele fizyczne, dT vs Tp, schematy walidacji,
- `docs/pkt6_7.md`: kalibracja zredukowana i analiza przestrzenna,
- `docs/dryft_zero_end.md`: dryft,
- `docs/niepewnosc_i_porownanie.md`: niepewność i tabela końcowa.

---

## 15. Słowniczek

| pojęcie | znaczenie |
|---|---|
| **ablacja** | eksperyment „co się stanie, jak usuniemy / zepsujemy ten element” |
| **AN-BL / AN-JOINT** | model fizyczny z kalibracją sekwencyjną / wspólną |
| **bias** | średni błąd ze znakiem: systematyczne zawyżanie albo zaniżanie |
| **bootstrap** | wielokrotne losowanie danych ze zwracaniem, żeby ocenić, jak bardzo wynik zależy od przypadku |
| **cecha** | liczba opisująca przykład, którą dostaje model (np. `mu_X`) |
| **czułość** | o ile zmienia się sygnał przy zmianie temperatury o 1 °C albo ciśnienia o 1 MPa |
| **czułość skrośna** | gdy reakcja na jedną wielkość zależy od drugiej (tu: czułość na ciśnienie od temperatury) |
| **D-optymalny plan** | wybór punktów pomiarowych dający najwięcej informacji o współczynnikach modelu |
| **ΔT (dT)** | zmiana temperatury względem stanu początkowego |
| **ekstrapolacja / interpolacja** | przewidywanie poza zakresem znanych danych / pomiędzy znanymi danymi |
| **fold** | jeden podział na trening i test w walidacji krzyżowej |
| **GHz** | jednostka przesunięcia widmowego; tu „o ile przesunął się kolor odbitego światła” |
| **hiperparametr** | „pokrętło” modelu ustawiane przed nauką |
| **kalibracja** | wyznaczenie współczynników modelu na pomiarach o znanej temperaturze i ciśnieniu |
| **kanał X / Y** | dwie polaryzacje światła w światłowodzie K-SHF; reagują inaczej na ciśnienie |
| **K-SHF** | światłowód z dwoma otworami bocznymi i eliptycznym rdzeniem |
| **LOCO / LOTO / LOSO / LOPO** | zostaw-jeden-stan / temperaturę / serię / ciśnienie na zewnątrz (schematy testu) |
| **m, d** | składowa wspólna (średnia kanałów, niesie temperaturę) i różnicowa (różnica, niesie ciśnienie) |
| **MAE, RMSE, MSE** | miary średniego błędu; RMSE mocniej karze duże pomyłki |
| **model** | przepis zamieniający cechy na przewidywania |
| **MPa** | megapaskal, jednostka ciśnienia (ok. 10 atmosfer) |
| **N/A** | model nie dał się skalibrować, bo w treningu brakowało potrzebnych danych |
| **nested CV** | walidacja zagnieżdżona: pokrętła wybierane tylko na danych treningowych |
| **OFDR / OBR** | metoda pomiaru / urządzenie Luna, które mierzy przesunięcie wzdłuż włókna |
| **parametr** | liczba, którą model dopasowuje do danych |
| **predykcja konforemna** | metoda wyznaczania zakresu „±”, w którym z zadaną pewnością leży prawda |
| **przeciek danych** | model ma dostęp do odpowiedzi z testu; wyniki wyglądają świetnie, ale nic nie znaczą |
| **przesunięcie widmowe** | o ile „przesunął się” odcisk palca włókna pod wpływem ciepła lub ciśnienia |
| **regresja** | przewidywanie liczby (a nie kategorii) |
| **regularyzacja (Ridge)** | kara za zbyt duże wagi, chroni przed dopasowaniem do szumu |
| **Residual Drift (RD)** | jak daleko przewidywanie dla `zero_end` jest od prawdziwego stanu początkowego |
| **ROI** | analizowany odcinek włókna (8,5–12 m, w komorze) |
| **rozpraszanie Rayleigha** | słabe odbicie światła od mikroskopijnych nierówności szkła; „odcisk palca” włókna |
| **seria** | jeden przebieg pomiarowy: jedna temperatura, jeden dzień, wszystkie ciśnienia |
| **stan / warunek** | jedna kombinacja (temperatura, ciśnienie) |
| **test Wilcoxona** | test sprawdzający, czy jeden model wygrywa z drugim konsekwentnie, czy przypadkiem |
| **Tp** | temperatura nastawiona na płycie grzewczej (inna niż temperatura włókna) |
| **uczenie maszynowe (ML)** | programy, które same dopasowują przepis do przykładów |
| **walidacja krzyżowa** | wielokrotny podział na trening i test, żeby ocena nie zależała od jednego losowania |
| **zero_start / zero_end** | pomiar przy 0 MPa na początku / na końcu serii |
| **zysk G** | o ile procent model zmniejsza błąd względem modelu odniesienia |
