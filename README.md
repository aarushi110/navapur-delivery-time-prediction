# Navapur Food Delivery Time Prediction (`delivery_minutes`)

**Team:** Cracker | **Best Public Leaderboard RMSE:** `6.03822` (down from `17.85429` baseline)

## 1. Problem Overview
Predict food delivery completion times (`delivery_minutes`) across **110,443 historical orders** in Navapur (`77,382` training rows and `33,061` test rows) using spatial coordinates, order economics, vehicle and rating metadata, and multi-partner delivery logs.

---

## 2. Key Forensic Data Discoveries
Our exploratory audit uncovered **11 hidden structural signals** in the raw logs:

1. **Three Merged Partner Schemas (`partner_style`):** Non-overlapping `order_time` and `payment_method` formats (`ISO-8601 + Z` vs. `DD-MM-YYYY + lowercase` vs. `YYYY-MM-DD + TitleCase`) correspond to three distinct delivery partners with a **+13.8-minute operational gap** (`Partner_1` mean `51.80 mins` vs. `Partner_3` `38.04 mins`).
2. **UTC-to-IST Clock Alignment:** `Partner_1` logged timestamps in UTC (`Z`), shifting Indian lunch and dinner peaks backward by 5.5 hours until converted to IST (`+5h 30m`).
3. **Structured Missingness & Standardized Taxonomies:** Missing `rider_age` values (10.2% of train) occur exclusively in `Partner_2` with no systematic delay bias (`40.32` vs. `39.97 mins`) and were preserved natively for tree splits. Twelve variant vehicle strings and eleven payment strings were standardized into clean taxonomies.
4. **Vehicle Speed Physics (`est_travel_mins`):** Dividing Manhattan road distance (`|Δlat| × 111 + |Δlon| × 106.4`) by realistic vehicle speeds (`motorcycle: 28 km/h`, `scooter: 24 km/h`, `ev: 20 km/h`, `bicycle: 12 km/h`) produced our strongest single predictor (`r = 0.580`).
5. **City-Wide Weather & Storm Anomalies:** Specific storm dates (e.g., `2026-12-03` averaging `62.7 mins` vs. `40.3 mins` baseline) and localized bursts are captured via out-of-fold temporal encoding and **3D Space-Time Residual KNN**.
6. **Non-Linear EV Range Threshold (`> 6 km`):** Electric vehicle delivery times jump from `42.84 mins` (`≤ 6 km`) to `72.07 mins` (`> 6 km`, `18.8%` extreme delay rate > 90 mins), while bicycles are capped at `6 km`.
7. **Rider Rating Reliability Threshold (`≤ 4.4`):** Orders handled by riders rated `≤ 4.4` exhibit 3×–8× higher extreme tail-delay rates (`2.7%–6.6%`) compared to riders rated `> 4.4` (`0.8%`).
8. **Entity Reconstruction — Kitchens (`exact_rest_id`):** Per-cuisine 250 m Agglomerative Clustering combined with rating disambiguation merges `±50 m` GPS-jittered coordinates into **724 unified restaurant entities**.
9. **Entity Reconstruction — Riders & Dispatch Queues (`rider_zone_id`):** Grouping `(partner_style, rider_vehicle, rider_age, rider_rating, rest_zone)` reconstructs individual rider profiles and exposes a **+7.04-minute active-delivery queue bottleneck** when consecutive orders arrive within `0–15 minutes`.
10. **Entity Reconstruction — Customer Drop Hubs (`exact_cust_id`):** 100 m drop-off coordinate grouping identifies **4,265 high-density delivery hubs** (campuses, IT parks, gated complexes).
11. **Spatial Corridor & Timestamp Rounding Effects:** Directional displacement vectors (`dlat_km`, `dlon_km`), corridor crossings, and `Partner_2`'s 5-minute timestamp rounding (`is_5min_round`) capture localized route bottlenecks.

---

## 3. Repository Structure
```text
├── final_solution.ipynb   # Self-contained, single-click reproducible notebook
├── requirements.txt       # Python package dependencies
└── README.md              # Methodology, discoveries, and reproduction guide


Discovery 1: Reverse-Engineering the 3 Merged Delivery Partner Schemas

**Observation:**
Inspecting `.value_counts()` on `payment_method` (11 raw values) and `rider_vehicle` (12 raw values) reveals that the dataset merges logs from **three distinct partner systems**, each using its own naming convention:

| Partner Schema | Naming Style | `payment_method` Values | `rider_vehicle` Values |
| :--- | :--- | :--- | :--- |
| **Partner A** | Lowercase standard | `upi`, `cash`, `card`, `wallet` | `motorcycle`, `scooter`, `electric_scooter`, `bicycle` |
| **Partner B** | Title Case + local terms | `UPI`, `COD`, `Card`, `Wallet` | `Bike`, `Scooty`, `EV`, `Cycle` |
| **Partner C** | UPPERCASE / underscore | `CASH_ON_DELIVERY`, `CARD`, `WALLET` | `MOTORCYCLE`, `SCOOTER`, `E-SCOOTER`, `BICYCLE` |

*(Note: `cuisine` is already clean with 8 consistent categories across all partners.)*

**Why This Matters for Modeling:**
1. **Signal Consolidation:** Fragmenting identical vehicles (e.g., `Scooty`, `scooter`, `SCOOTER`) splits tree nodes unnecessarily. Normalizing them into 4 canonical vehicle types (`motorcycle`, `scooter`, `ev`, `bicycle`) and 4 canonical payment types (`upi`, `cash`, `card`, `wallet`) restores full sample size per category.
2. **Hidden Partner ID:** Before normalizing, we can extract a `partner_schema` feature from the raw naming pattern to test whether certain partners have systematically slower dispatch or different timestamp logging.



Discovery 2: Delivery Speed Varies Dramatically by Partner System

**Evidence:**
Grouping `delivery_minutes` by our reconstructed `partner_style` feature proves that the three merged delivery partners operate at very different average speeds:

| Partner System | Order Count (`train`) | Mean Delivery Time | Median Delivery Time |
| :--- | :---: | :---: | :---: |
| **Partner_1** (UPPERCASE schema) | 8,534 | **51.80 mins** | **48.0 mins** |
| **Partner_2** (Title Case vehicles) | 31,648 | **39.82 mins** | **37.0 mins** |
| **Partner_3** (Lowercase vehicles) | 37,200 | **38.04 mins** | **35.0 mins** |

**Impact on Modeling:**
`Partner_1` orders take **~13.8 minutes longer** on average than `Partner_3` orders. Explicitly engineering `partner_style` prevents large under-predictions on `Partner_1` rows, which directly reduces squared error (RMSE).



Discovery 3: Partner-Specific Timestamp Formats & UTC Timezone Offset

**Observation:**
Inspecting raw `order_time` strings grouped by `partner_style` reveals that each delivery partner logs timestamps in a different format and timezone:

| Partner System | Raw `order_time` Example | Format & Timezone | Required Fix |
| :--- | :--- | :--- | :--- |
| **Partner_1** | `2026-12-25T06:20:40Z` | ISO 8601 in **UTC (`Z`)** | Parse as UTC and convert to **IST (`+05:30`)** |
| **Partner_2** | `28-01-2027 10:55` | Day-first (`DD-MM-YYYY HH:MM`) in IST | Parse explicitly with `format='%d-%m-%Y %H:%M'` |
| **Partner_3** | `2027-01-21 08:17:26` | Standard (`YYYY-MM-DD HH:MM:SS`) in IST | Parse explicitly with `format='%Y-%m-%d %H:%M:%S'` |

**Why This Matters for Modeling:**
1. **Preventing a 5.5-Hour Clock Shift:** Without converting `Partner_1` from UTC to IST, lunch and dinner rush-hour orders appear at ~6:30 AM and ~1:30 PM instead of 12:00 PM and 7:00 PM, distorting traffic features.
2. **Preventing Day/Month Swaps:** Parsing `Partner_2` without `dayfirst=True` / explicit `%d-%m-%Y` format risks swapping days and months (e.g., `09-12-2026`), corrupting day-of-week and city-wide congestion features.



Discovery 4: Reconstructing Hidden `restaurant_id` Despite GPS Coordinate Jitter

**Observation:**
Although `restaurant_id` was removed for privacy, grouping exact 5-decimal coordinates (`restaurant_lat`, `restaurant_lon`) produced **58,014 unique points** across 77,382 training orders—indicating small `±0.0005°` (~50 m) GPS jitter added per order. However, rounding coordinates to **3 decimal places (~110 m spatial resolution)** collapses those jittered coordinates into **821 distinct restaurant hubs**, with high-volume restaurants handling **1,000 to 2,170 orders** each:

| Reconstructed Restaurant Grid (`round(3)`) | Training Orders |
| :--- | :---: |
| `16.510_75.070` | 2,170 |
| `16.528_75.002` | 1,797 |
| `16.503_74.994` | 1,446 |
| `16.529_75.002` | 1,329 |
| `16.541_75.033` | 1,313 |

**Why This Matters for Modeling:**
Combining `restaurant_lat.round(3) + restaurant_lon.round(3) + cuisine` reconstructs individual restaurant identities, enabling us to engineer:
1. **Per-Restaurant Kitchen Prep Speed:** Out-of-fold target encoding capturing slow vs. fast kitchens.
2. **Real-Time Kitchen Congestion:** Exact hourly order volume per restaurant (`true_rest_orders_in_hour`) across combined `train + test` orders.



Discovery 5. Temporal Train/Test Overlap, Weather/Surge Dates & Vehicle Speed Physics
* **Evidence:**
  * **Random Temporal Split & Shuffled IDs:** Both `train.csv` (77,382 rows) and `test.csv` (33,061 rows) span the exact same timeline (`2026-10-01` to `2027-01-28`, totaling `110,443` orders with `id` `0`–`110,442` randomly split 70/30 rather than chronologically ordered).
  * **Date-Specific Weather & Event Spikes:** Residual error analysis revealed sharp city-wide slowdowns on specific dates and hours (e.g., `2026-12-03` averaging **47.71 mins** vs. `40.89 mins` predicted, and `2026-10-29` averaging **48.05 mins** vs. `41.36 mins` predicted), where even short `< 2 km` deliveries exceeded 120 minutes.
  * **Vehicle Speed Nonlinearity:** Error breakdown by vehicle showed much larger variance on slower vehicles (`bicycle` RMSE **10.09 mins** and `ev` **7.84 mins** vs. `motorcycle` **6.32 mins** and `scooter` **6.55 mins**).
* **Action Taken:**
  1. Dropped the non-predictive random `id` column to prevent overfitting.
  2. Leveraged the exact temporal overlap between `train` and `test` by computing **strict nested out-of-fold target encodings** on `date_hour` and `date_str` (capturing date/hour storm and surge spikes without target leakage) alongside combined `train + test` hourly order volumes.
  3. Engineered **vehicle-specific estimated travel times** (`manhattan_km / vehicle_speed`) and peak-hour distance interactions to capture non-linear travel delays on bicycles and EVs.



Discovery 6. Non-Linear EV Range / Battery-Drain Threshold Beyond 6 km
* **Evidence:**
  * Segmenting delivery times and extreme delays (`> 90 minutes`) by `rider_vehicle` and trip distance (`haversine_km > 6.0`) revealed a sharp physical threshold on Electric Vehicles (`ev`) and strict range limits on bicycles:

| Vehicle Type | Short Trips (`≤ 6 km`) Mean | Short Trips Extreme Rate (`>90m`) | Long Trips (`> 6 km`) Mean | Long Trips Extreme Rate (`>90m`) |
| :--- | :---: | :---: | :---: | :---: |
| **EV** | 42.84 mins | 2.4% | **72.07 mins** | **18.8%** |
| **Scooter** | 37.54 mins | 0.8% | 61.48 mins | 7.4% |
| **Motorcycle** | 35.56 mins | 0.4% | 55.44 mins | 4.9% |
| **Bicycle** | 44.91 mins | 3.7% | *0 orders (capped at 6 km)* | — |

* **Action Taken:** Engineered explicit non-linear vehicle physics features—`ev_long_trip` (`ev` + `haversine_km > 6.0`), quadratic distance penalty (`ev_x_dist_sq`), and vehicle-specific estimated transit times (`manhattan_km / speed_kmh`).



Discovery 7. Rider Rating Reliability Threshold (`> 4.4` vs. `≤ 4.4`)
* **Evidence:**
  * Binning orders by `rider_rating` showed a steep jump in both average delivery time and extreme tail delays (`> 90 minutes`) below a `4.4` rating:
    * **`rider_rating` (4.4, 5.0]:** Mean **37.65 mins**, extreme delay rate **0.8%** (41,650 orders)
    * **`rider_rating` (4.1, 4.4]:** Mean **42.59 mins**, extreme delay rate **2.7%** (16,103 orders)
    * **`rider_rating` (3.8, 4.1]:** Mean **43.40 mins**, extreme delay rate **3.1%** (17,924 orders)
    * **`rider_rating` ≤ 3.8:** Mean **50.31 mins**, extreme delay rate **6.6%** (1,705 orders)
* **Action Taken:** Added a `low_rider_rating` threshold flag (`rider_rating <= 4.4`) and a `(5.0 - rider_rating) * manhattan_km` interaction term so models capture slower navigation/dispatch speeds on lower-rated riders.



Discovery 8. Eliminating Grid-Boundary Splits on High-Delay Restaurants via 250 m Haversine Clustering
* **Evidence:**
  * Rounding restaurant coordinates to 3 decimal places (`round(3)`) accidentally split single high-delay kitchens sitting near a decimal boundary into separate IDs (e.g., `16.575_75.051_Biryani` at **74.95 mins** mean and `16.575_75.05_Biryani` at **71.41 mins** mean—the same kitchen ~100 m apart, compared to the 40.3-minute city average).
* **Action Taken:** Replaced rigid decimal rounding with **per-cuisine Agglomerative Haversine Clustering (`250 m` threshold)** to merge split restaurant coordinates into unified kitchen entities (`cluster_rest_id`), then extracted leak-free out-of-fold kitchen prep speed and subtracted restaurant/distance baselines before computing Space-Time KNN weather/traffic surges (`knn_pure_surge`).


Discovery 9. Reconstructing Rider Identities & Active-Delivery Queue Bottlenecks
* **Evidence:**
  * Grouping orders by `(partner_style, rider_vehicle, rider_age, rider_rating)` collapsed 77,382 orders into **300 distinct rider signatures**, showing up to a **13.5-minute speed gap** between fast and slow riders (e.g., `Partner_3_motorcycle_26.0_4.7` averaging **31.45 mins** vs. `Partner_2_scooter_20.0_4.0` averaging **45.01 mins**).
  * Further segmenting riders by their operating neighborhood (`rider_zone_id`, 6,644 rider-zone pairs) separated riders who shared missing `rider_age` values (`Partner_2`) and revealed a sharp **active-delivery queue bottleneck**: when a rider received a consecutive order within **0–15 minutes** of their previous dispatch, delivery time jumped from **38.57 mins to 45.61 mins (+7.04 mins)**.
* **Action Taken:** Engineered `rider_id` and `rider_zone_id` out-of-fold speed encodings (`te_rider_id`, `te_rider_zone_id`), total rider experience (`rider_total_orders`), hourly rider load (`rz_orders_in_hour`), and inter-order dispatch gaps (`rz_prev_gap`, `rz_next_gap`).



Discovery 10. High-Density Customer Drop Hubs (Campuses, IT Parks & Gated Complexes)
* **Evidence:**
  * Spatial grid grouping of drop-off coordinates (`~150 m` resolution) identified **3,971 customer drop hubs**, with the top 3 high-density hubs alone accounting for **9,758 training orders** (`3,547`, `3,163`, and `3,048` orders respectively)—representing major campuses, IT parks, or gated complexes with distinct security/gate wait times.
* **Action Taken:** Reconstructed `cust_hub_id` across combined `train + test` logs to capture hourly drop-hub congestion (`cust_hub_orders_in_hour`) and leak-free out-of-fold hub drop delays (`te_cust_hub_id`).



Discovery 11. Spatial Barrier Crossings & Bicycle Transit Penalties
* **Evidence:**
  * Residual audit of the top 15 worst errors (`v8 95% inlier RMSE = 4.62 mins` vs. `6.38 mins` overall) showed that **10 of the 15 largest outliers (`120–171 mins`)** occurred on **bicycles** crossing major latitudinal/longitudinal corridors in South-Central Navapur (`lat ~ 16.50` and `lon ~ 75.04`).
* **Action Taken:** Added directional displacement vectors (`dlat_km`, `dlon_km`), corridor-crossing flags (`cross_lat_1650`, `cross_lat_1652`, `cross_lon_7504`), and bicycle-specific barrier interaction terms (`bike_x_cross1650`, `bike_x_cross7504`).
