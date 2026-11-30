
from sqlalchemy import text
from db_connection import engine


def refresh_analytics():

    with engine.begin() as connection:

        print("Refreshing daily telemetry summary...")

        connection.execute(text("""
            DROP TABLE IF EXISTS analytics.daily_telemetry_summary;
        """))

        connection.execute(text("""
            CREATE TABLE analytics.daily_telemetry_summary AS
            SELECT
                dataset,
                DATE(timestamp) AS observation_date,
                COUNT(*) AS total_observations,

                COUNT(*) FILTER (
                    WHERE label = 1
                ) AS anomaly_count,

                COUNT(*) FILTER (
                    WHERE label = 0
                ) AS normal_count,

                ROUND(AVG(value)::numeric, 2) AS average_value,
                ROUND(MAX(value)::numeric, 2) AS maximum_value,
                ROUND(MIN(value)::numeric, 2) AS minimum_value,

                ROUND(
                    COUNT(*) FILTER (WHERE label = 1) * 100.0
                    / NULLIF(COUNT(*), 0),
                    2
                ) AS anomaly_percentage

            FROM staging.telemetry_observations
            GROUP BY dataset, DATE(timestamp);
        """))

        print("Daily summary created.")

        print("Refreshing hourly anomaly summary...")

        connection.execute(text("""
            DROP TABLE IF EXISTS analytics.hourly_anomaly_summary;
        """))

        connection.execute(text("""
            CREATE TABLE analytics.hourly_anomaly_summary AS
            SELECT
                dataset,
                DATE_TRUNC('hour', timestamp) AS observation_hour,
                COUNT(*) AS anomaly_count,
                ROUND(AVG(value)::numeric, 2)
                    AS average_anomaly_value,
                ROUND(MAX(value)::numeric, 2)
                    AS peak_anomaly_value,
                COUNT(DISTINCT source_file) AS affected_files

            FROM staging.telemetry_observations
            WHERE label = 1
              AND timestamp IS NOT NULL
            GROUP BY
                dataset,
                DATE_TRUNC('hour', timestamp);
        """))

        print("Hourly anomaly summary created.")

    print("\nAnalytics refresh completed successfully!")


if __name__ == "__main__":
    refresh_analytics()
