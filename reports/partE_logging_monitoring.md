
# Part E – Task 4: Structured Logging and Monitoring

## 1. Objective

The objective is to implement structured logging in the Zomato Order Intelligence API to monitor application activity and prediction requests.

## 2. Implementation

A custom JSON logging formatter was created in `api/logging_config.py`.

The logger records:
- Timestamp in UTC.
- Log severity level.
- Event message.
- Module name.
- Additional event information.

Logging was integrated into `api/main.py` to record API startup, health checks, ETA prediction requests and prediction completion.

## 3. Testing and Results

The API was started locally using Uvicorn on port 8001.

Command:

`python -m uvicorn api.main:app --host 127.0.0.1 --port 8001`

The following tests were completed:

| Test | Result |
|---|---|
| API startup logging | PASS |
| Health-check logging | PASS |
| ETA request logging | PASS |
| ETA completion logging | PASS |
| HTTP health response | 200 OK |
| HTTP prediction response | 200 OK |

The sample ETA request for restaurant ID 185 returned a predicted delivery time of 65.7 minutes.

The JSON logs successfully recorded the restaurant ID and predicted delivery time.

Uvicorn also generated access logs showing the HTTP requests and response status codes.

## 4. Conclusion

Structured logging was successfully integrated and tested. The application now records important API events in JSON format, making it easier to monitor requests and investigate application activity.

## 5. Files Created or Updated

- `api/logging_config.py`
- `api/main.py`
- `reports/partE_logging_monitoring.md`
