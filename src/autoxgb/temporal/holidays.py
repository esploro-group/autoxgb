"""Holiday calendar and special events for time-series features."""

from datetime import date as Date
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

try:
    import holidays as holidays_lib

    HOLIDAYS_AVAILABLE = True
except ImportError:
    HOLIDAYS_AVAILABLE = False


class HolidayCalendar:
    """Holiday calendar for generating time-series features.

    Supports multiple countries and custom events.

    Args:
        country: Country code (e.g., 'US', 'UK', 'CA')
        years: List of years to include holidays for
        include_custom: If True, always add the ``is_custom_event`` column
            (all False when no custom events exist). If False, never add it,
            whatever custom events have been added.

    Raises:
        ValueError: If the country is not supported, or if the optional
            ``holidays`` package is missing and the country is not ``"US"``.

    Example:
        >>> calendar = HolidayCalendar(country='US')
        >>> calendar.add_custom_event('Black Friday', ['2024-11-29'])
        >>> features = calendar.generate_features(dates)
    """

    def __init__(
        self,
        country: str = "US",
        years: Optional[List[int]] = None,
        include_custom: bool = True,
    ):
        self.country = country
        self.years = years or [
            datetime.now().year - 1,
            datetime.now().year,
            datetime.now().year + 1,
        ]
        self.include_custom = include_custom

        self.custom_events: Dict[str, set[Date]] = {}
        self._holiday_dates: set = set()
        self._initialize_holidays()

    def _initialize_holidays(self):
        """Initialize holiday dates for specified country and years.

        Raises:
            ValueError: If the country is not supported by the ``holidays``
                package, or if ``holidays`` is not installed and the country
                is not ``"US"``.
        """
        if not HOLIDAYS_AVAILABLE:
            if self.country != "US":
                raise ValueError(
                    f"Holidays for country {self.country!r} need the 'holidays' package. "
                    "Install it with `pip install holidays`, or use country='US' "
                    "for the built-in US federal holidays."
                )
            # Fallback to basic US holidays
            self._holiday_dates = self._get_basic_us_holidays()
            return

        try:
            # Get holidays for specified country
            country_holidays = holidays_lib.country_holidays(self.country, years=self.years)
        except NotImplementedError as exc:
            raise ValueError(
                f"Country {self.country!r} is not supported by the 'holidays' package. "
                "Use a supported country code such as 'US' or 'GB'; "
                "HolidayCalendar.get_supported_countries() lists them."
            ) from exc
        self._holiday_dates = set(country_holidays.keys())

    def _ensure_years_covered(
        self, dates: Union[pd.Series, pd.DatetimeIndex]
    ) -> Union[pd.Series, pd.DatetimeIndex]:
        """Ensure holiday dates cover all years in the date range.

        Returns:
            dates converted to datetime if needed
        """
        if isinstance(dates, pd.Series):
            # Check if series contains Period objects
            if len(dates) > 0 and isinstance(dates.iloc[0], pd.Period):
                dates = dates.dt.to_timestamp()
            # If it's already a datetime series, ensure it's a DatetimeIndex
            elif (
                not isinstance(dates.dtype, pd.DatetimeTZDtype) and dates.dtype != "datetime64[ns]"
            ):
                dates = pd.to_datetime(dates)

        # The closest holiday can fall just outside the first or last data year.
        min_year = dates.min().year - 1
        max_year = dates.max().year + 1

        # Check if we need to expand years
        current_min = min(self.years)
        current_max = max(self.years)

        if min_year < current_min or max_year > current_max:
            # Expand years range
            new_min = min(min_year, current_min)
            new_max = max(max_year, current_max)
            self.years = list(range(new_min, new_max + 1))
            # Reinitialize holidays with expanded range
            self._initialize_holidays()

        return dates

    def _get_basic_us_holidays(self) -> set:
        """Get basic US federal holidays as fallback."""
        holiday_dates = set()

        for year in self.years:
            # New Year's Day
            holiday_dates.add(datetime(year, 1, 1).date())

            # Independence Day
            holiday_dates.add(datetime(year, 7, 4).date())

            # Christmas
            holiday_dates.add(datetime(year, 12, 25).date())

            # Thanksgiving (4th Thursday of November)
            nov_first = datetime(year, 11, 1)
            day_of_week = nov_first.weekday()
            days_until_thursday = (3 - day_of_week) % 7
            first_thursday = nov_first + timedelta(days=days_until_thursday)
            thanksgiving = first_thursday + timedelta(weeks=3)
            holiday_dates.add(thanksgiving.date())

        return holiday_dates

    @staticmethod
    def _normalise_event_date(date: Union[str, datetime, pd.Timestamp, Date]) -> Date:
        """Convert a date-like value to its calendar date."""
        if date is pd.NaT:
            raise ValueError("Event date must be a valid calendar date")
        # Feature generation usually supplies Timestamp objects; avoid parsing them again.
        if isinstance(date, datetime):
            return date.date()
        if isinstance(date, Date):
            return date
        parsed = pd.to_datetime(date)
        if not isinstance(parsed, pd.Timestamp) or pd.isna(parsed):
            raise ValueError("Event date must be a valid calendar date")
        return parsed.date()

    def add_custom_event(
        self,
        event_name: str,
        dates: Union[
            str,
            datetime,
            pd.Timestamp,
            Date,
            Sequence[Union[str, datetime, pd.Timestamp, Date]],
        ],
    ):
        """Add custom event to calendar.

        Args:
            event_name: Name of the event
            dates: Dates for the event, in any supported date format. A
                single date string, ``date``, ``datetime`` or ``Timestamp``
                is treated as a one-item list.

        Raises:
            ValueError: If any date is invalid
        """
        if isinstance(dates, (str, datetime, Date)):
            dates = [dates]
        event_dates = set()
        for date in dates:
            try:
                event_dates.add(self._normalise_event_date(date))
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f"Invalid date {date!r} for custom event {event_name!r}") from exc

        self.custom_events[event_name] = event_dates

    def is_holiday(self, date: Union[str, datetime, pd.Timestamp, Date]) -> bool:
        """Check if date is a holiday.

        Args:
            date: Date to check

        Returns:
            True if holiday, False otherwise
        """
        if isinstance(date, str):
            date = pd.to_datetime(date).date()
        elif isinstance(date, pd.Timestamp):
            date = date.date()
        elif isinstance(date, datetime):
            date = date.date()

        if not (min(self.years) <= date.year <= max(self.years)):
            self._ensure_years_covered(pd.DatetimeIndex([date]))
        return date in self._holiday_dates

    def is_custom_event(self, date: Union[str, datetime, pd.Timestamp, Date]) -> bool:
        """Check if date is a custom event.

        Args:
            date: Date to check

        Returns:
            True if custom event, False otherwise
        """
        event_date = self._normalise_event_date(date)
        return any(event_date in event_dates for event_dates in self.custom_events.values())

    def generate_features(
        self,
        dates: Union[pd.Series, pd.DatetimeIndex, pd.PeriodIndex, List],
        prefix: str = "",
    ) -> pd.DataFrame:
        """Generate holiday features for dates.

        Args:
            dates: Dates to generate features for. Period inputs use the start of each period.
            prefix: Prefix for feature names

        Returns:
            DataFrame with one column per feature (all names prefixed with `prefix`):
                - `is_holiday`: whether each date is a holiday.
                - `is_custom_event`: whether each date is a custom event (included when
                  `include_custom` is true).
                - `days_to_next_holiday`: number of days until the next holiday.
                - `days_since_last_holiday`: number of days since the last holiday.
                - `is_major_holiday`: the integer form of `is_holiday`; it currently
                  equals `is_holiday` as an integer and is not a separate subset.

        Raises:
            ValueError: If a date is missing, with its first zero-based position.
        """
        if isinstance(dates, pd.PeriodIndex):
            dates = dates.to_timestamp()
        elif not isinstance(dates, (pd.Series, pd.DatetimeIndex)):
            dates = pd.to_datetime(dates)

        missing = pd.isna(dates)
        if missing.any():
            raise ValueError(
                f"dates contain a missing value at position {missing.argmax()}; "
                "drop or fill missing dates before generating holiday features"
            )

        # Ensure we have holidays for all years in the date range
        # Also converts Period dates to Timestamps if needed
        dates = self._ensure_years_covered(dates)

        features = pd.DataFrame(index=range(len(dates)))

        # Basic holiday indicator - use Python bool to ensure identity checks work
        is_holiday_list = [bool(self.is_holiday(d)) for d in dates]
        features[f"{prefix}is_holiday"] = pd.Series(is_holiday_list, dtype=object)

        # Custom event indicator - controlled solely by include_custom
        if self.include_custom:
            is_custom_list = [bool(self.is_custom_event(d)) for d in dates]
            features[f"{prefix}is_custom_event"] = pd.Series(is_custom_list, dtype=object)

        # Days to next holiday
        features[f"{prefix}days_to_next_holiday"] = self._days_to_next_holiday(dates)

        # Days since last holiday
        features[f"{prefix}days_since_last_holiday"] = self._days_since_last_holiday(dates)

        # Integer form of is_holiday; no separate list of major holidays exists yet.
        features[f"{prefix}is_major_holiday"] = features[f"{prefix}is_holiday"].astype(int)

        return features

    def _days_to_next_holiday(self, dates: Union[pd.Series, pd.DatetimeIndex]) -> np.ndarray:
        """Calculate days to next holiday."""
        days_to_next = np.zeros(len(dates))

        for i, date in enumerate(dates):
            # Convert to datetime if needed
            if isinstance(date, str):
                date = pd.to_datetime(date)
            elif isinstance(date, pd.Period):
                date = date.to_timestamp()

            # Find next holiday
            min_days = 365
            current_date = date.date() if isinstance(date, (datetime, pd.Timestamp)) else date

            for holiday_date in self._holiday_dates:
                # Ensure both dates are date objects for comparison
                hol_date = (
                    holiday_date.date()
                    if isinstance(holiday_date, (datetime, pd.Timestamp))
                    else holiday_date
                )
                if hol_date > current_date:
                    days = (hol_date - current_date).days
                    if days < min_days:
                        min_days = days

            days_to_next[i] = min_days if min_days < 365 else 0

        return days_to_next

    def _days_since_last_holiday(self, dates: Union[pd.Series, pd.DatetimeIndex]) -> np.ndarray:
        """Calculate days since last holiday."""
        days_since = np.zeros(len(dates))

        for i, date in enumerate(dates):
            # Convert to datetime if needed
            if isinstance(date, str):
                date = pd.to_datetime(date)
            elif isinstance(date, pd.Period):
                date = date.to_timestamp()

            # Find last holiday
            closest_days = None
            current_date = date.date() if isinstance(date, (datetime, pd.Timestamp)) else date

            for holiday_date in self._holiday_dates:
                hol_date = (
                    holiday_date.date()
                    if isinstance(holiday_date, (datetime, pd.Timestamp))
                    else holiday_date
                )
                if hol_date < current_date:
                    days = (current_date - hol_date).days
                    if closest_days is None or days < closest_days:
                        closest_days = days

            days_since[i] = closest_days if closest_days is not None else 0

        return days_since

    def get_holidays_in_range(
        self,
        start_date: Union[str, datetime, Date],
        end_date: Union[str, datetime, Date],
    ) -> List[Date]:
        """Get all holidays in a date range.

        Args:
            start_date: Start date
            end_date: End date

        Returns:
            List of holiday dates in range

        Raises:
            ValueError: If ``start_date`` is after ``end_date``.
        """
        if isinstance(start_date, str):
            start_date = pd.to_datetime(start_date).date()
        elif isinstance(start_date, (datetime, pd.Timestamp)):
            start_date = start_date.date() if hasattr(start_date, "date") else start_date

        if isinstance(end_date, str):
            end_date = pd.to_datetime(end_date).date()
        elif isinstance(end_date, (datetime, pd.Timestamp)):
            end_date = end_date.date() if hasattr(end_date, "date") else end_date

        if start_date > end_date:
            raise ValueError(
                f"start_date {start_date} is after end_date {end_date}; "
                "pass the two ends of the range in order."
            )

        # Create a date range to ensure years are covered
        date_range = pd.date_range(start=start_date, end=end_date, freq="D")
        self._ensure_years_covered(date_range)

        holidays_in_range = [h for h in self._holiday_dates if start_date <= h <= end_date]

        return sorted(holidays_in_range)

    @staticmethod
    def get_supported_countries() -> List[str]:
        """Get list of supported country codes.

        Returns:
            List of country codes
        """
        if not HOLIDAYS_AVAILABLE:
            return ["US"]  # Only basic US holidays available

        return list(holidays_lib.list_supported_countries().keys())
