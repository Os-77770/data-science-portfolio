# Data dictionary

Source: `data/hotel_bookings.csv` — the Kaggle **Hotel Booking Demand**
dataset (Antonio, Almeida & Nunes 2019), 119,390 bookings from two
hotels in Portugal, arrivals July 2015 to August 2017. Obtained via the
TidyTuesday mirror of the same file (rfordatascience/tidytuesday,
2020-02-11), which republishes the Kaggle CSV unchanged. This is real
hotel booking data, not synthetic. ADR (average daily rate) is in
euros — the hotels are in Portugal.

## Raw file (32 columns, 119,390 rows)

| Column | Meaning |
|---|---|
| hotel | Which hotel: City Hotel (79,330 bookings) or Resort Hotel (40,060) |
| is_canceled | 1 if the booking was canceled or a no-show, else 0 |
| lead_time | Days between booking and arrival |
| arrival_date_year / arrival_date_month / arrival_date_day_of_month | Arrival date (rebuilt into `arrival_date` in the analysis) |
| arrival_date_week_number | ISO week number of arrival |
| stays_in_weekend_nights / stays_in_week_nights | Nights stayed; their sum is `room_nights` |
| adults / children / babies | Guests on the booking (children has 4 missing values, filled with 0) |
| meal | Meal package booked (BB, HB, FB, SC, Undefined) |
| country | Guest country of origin (488 missing) |
| market_segment | How the booking came in: Online TA, Offline TA/TO, Groups, Direct, Corporate, Complementary, Aviation |
| distribution_channel | Direct, TA/TO, Corporate, GDS, Undefined |
| is_repeated_guest | 1 if the guest had stayed before |
| previous_cancellations / previous_bookings_not_canceled | Guest history |
| reserved_room_type / assigned_room_type | Room type requested vs given |
| booking_changes | Number of changes made to the booking |
| deposit_type | No Deposit (104,641), Non Refund (14,587), Refundable (162) |
| agent / company | Travel agent / company ID (often missing — most bookings have none) |
| days_in_waiting_list | Days the booking spent on a waiting list |
| customer_type | Transient, Contract, Transient-Party, Group |
| adr | Average daily rate in euros — the price per night for the booking |
| required_car_parking_spaces | Parking spaces requested |
| total_of_special_requests | Number of special requests on the booking |
| reservation_status | Final outcome: Check-Out (75,166), Canceled (43,017), No-Show (1,207) |
| reservation_status_date | Date the final status was recorded |

## Derived tables

`data/monthly_demand.csv` — one row per month x hotel (plus an
Overall row): bookings, checked-out / canceled / no-show counts,
realized room-nights (Check-Out bookings only), room-nights booked,
mean ADR, realized revenue (ADR x room-nights for Check-Out
bookings) and revenue at risk (ADR x room-nights for Canceled
bookings). 26 months x 3 series = 78 rows.

`data/monthly_panel.csv` — one row per month x hotel (52 rows) for
the elasticity regression: realized room-nights, mean ADR, mean lead
time, online-TA share, direct share, cancellation rate, log demand,
log ADR, calendar month, and a month index. Built from the
elasticity sample only: bookings with 0 < ADR <= 500 (1,963 bookings
dropped — ADR of 0 or below is mostly complimentary stays, not a
market price, and ADR above 500 is a handful of extreme outliers up
to 5,400).

`data/adr_bands.csv` — cancellation rate and revenue by ADR band
(under 60, 60–90, 90–120, 120–160, 160–500 euros), overall and for
No-Deposit bookings only, from the same elasticity sample.

## Notes on the data

- The first two months (Jul–Aug 2015) look partial: City Hotel
  realized only 1,017 room-nights in Jul 2015, well below the
  ~5,000+ it records in later summers. The recording window starts
  in July 2015, so early coverage is probably incomplete. I kept
  those months in the model and note them as outliers in the
  residual plot; the holdout (Mar–Aug 2017) is unaffected.
- ADR can be zero or negative for complimentary stays, and one
  booking has an ADR of 5,400. Both are handled by the elasticity
  sample cut (0 < ADR <= 500), which is stated wherever it applies.
- `reservation_status_date` runs to Sep 2017, after the last arrival
  month (Aug 2017) — statuses were recorded after checkout.
- Canceled bookings still carry an ADR: it is the rate that was
  quoted when the booking was made. "Revenue at risk" values those
  canceled room-nights at their quoted ADR. It is the value of the
  canceled bookings, not lost revenue — some of those rooms were
  almost certainly rebooked.
