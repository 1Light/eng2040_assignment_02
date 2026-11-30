# Project Definitions

## 1. Reservations

| Term | Definition |
|---|---|
| Valid stay duration | `check_out > check_in`. The reservation covers at least one rental night. |
| Invalid stay duration | `check_out <= check_in`. |
| Reservation creation date | The calendar date extracted from `created_at`, which records when the reservation was created in the system. |
| Valid reservation creation date | `booking_time_valid = True`. The reservation creation date is on or before the check-in date. |
| Unreliable reservation creation date | `booking_time_valid = False`. The reservation creation date is after the check-in date. |
| Qualifying reservation status | CONFIRMED, STAYING, PAID, MODIFIED or NO_SHOW. |
| Non-qualifying reservation status | INQUIRY, CANCELLED, EXPIRED, BLOCKED, UNKNOWN, PENDING, OWNER, UNAVAILABLE or CANCELLED_BY_OWNER. |
| Relevant reservation | A reservation covering at least one rental night within the snapshot rental date range (August 15, 2026 to January 6, 2027, inclusive). |
| Matching reservation | A reservation with the same `listing_id` as the snapshot record and satisfying `check_in <= night < check_out`. |
| Overlapping bookings | Multiple reservations with qualifying reservation statuses covering the same property and rental night. |

## 2. Snapshots

| Term | Definition |
|---|---|
| Available rental night | `available = True`. The rental night is open for booking at the time of the snapshot. |
| Unavailable rental night | `available = False`. The rental night is not open for booking at the time of the snapshot. |
| Unknown availability | The value of `available` is missing. |
| Same-day rental night | `snapshot_date = night`. |
| Valid advertised price | A finite, numeric `rate` greater than zero. |
| Invalid advertised price | A non-numeric, non-finite, zero or negative `rate`. |
| Missing advertised price | A snapshot record without a recorded `rate`. |
| Exchange rate date (`exchange_rate_date`) | The publication date of the historical exchange rate used to convert the advertised price to EUR. |
| Advertised price in EUR (`rate_eur`) | The original advertised price divided by the corresponding exchange rate. |
| Minimum stay requirement (`min_stay`) | The minimum number of nights a customer is required to book. |
| Days from snapshot to rental night (`days_from_snapshot_to_rental_night`) | The number of calendar days between `snapshot_date` and `night`, calculated as `night - snapshot_date`. |

## 3. Target Construction

| Term | Definition |
|---|---|
| Seven-day prediction window | The seven calendar days following `snapshot_date`, excluding the snapshot date itself. |
| Reservation data cutoff | The latest calendar date covered by the reservation dataset, based on the latest `created_at` date (November 8, 2026). |
| Complete prediction window | A seven-day prediction window whose final day is on or before the reservation data cutoff (November 8, 2026). |
| Incomplete prediction window | A seven-day prediction window whose final day is after the reservation data cutoff (November 8, 2026). |
| Positive label (1) | Assigned to an eligible snapshot record if at least one matching reservation has a qualifying reservation status, `booking_time_valid = True`, and a creation date within the seven-day prediction window. |
| Negative label (0) | Assigned to an eligible snapshot record if no matching reservation satisfies the conditions for a positive label and no exclusion rule applies. |
| Booking target (`booked_within_7_days`) | The binary target column indicating whether the rental night was booked within the seven-day prediction window. |
| Booking rate | The percentage of labeled snapshot records with `booked_within_7_days = 1`, calculated across the entire labeled dataset or a specified subset. |

## 4. Calendar Features

| Term | Definition |
|---|---|
| Day of week of rental night (`day_of_week_of_rental_night`) | The day of the week on which the rental night falls, represented by an integer from 0 (Monday) to 6 (Sunday). |
| Month of rental night (`month_of_rental_night`) | The calendar month in which the rental night falls, represented by an integer from 1 (January) to 12 (December). |
| Rental night is weekend (`rental_night_is_weekend`) | A binary feature equal to 1 if the rental night falls on Saturday or Sunday, and 0 otherwise. |
| Day of week of snapshot (`day_of_week_of_snapshot`) | The day of the week on which the snapshot was taken, represented by an integer from 0 (Monday) to 6 (Sunday). |