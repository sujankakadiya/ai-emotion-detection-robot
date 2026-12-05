from database.achievements import (
    get_user_unlocked_achievements,
    unlock_user_achievement,
)
from database.connection import (
    DatabaseConfigurationError,
    DatabaseConnectionError,
    DatabaseOperationError,
    get_database,
    get_mongo_client,
    ping_database,
    reset_connection_cache,
)
from database.history import (
    clear_user_history,
    count_user_history,
    delete_history_record,
    get_user_analytics,
    get_user_dashboard_stats,
    get_user_history,
    insert_detection_session,
    insert_emotion_record,
)

__all__ = [
    "DatabaseConfigurationError",
    "DatabaseConnectionError",
    "DatabaseOperationError",
    "clear_user_history",
    "count_user_history",
    "delete_history_record",
    "get_database",
    "get_mongo_client",
    "get_user_analytics",
    "get_user_dashboard_stats",
    "get_user_history",
    "get_user_unlocked_achievements",
    "insert_detection_session",
    "insert_emotion_record",
    "ping_database",
    "reset_connection_cache",
    "unlock_user_achievement",
]
