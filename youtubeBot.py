import os
import google_auth_oauthlib.flow
import googleapiclient.discovery
import googleapiclient.errors
import requests
import datetime
import time
import queue
import threading

last_processed_time = None  # Track the last processed message timestamp
command_queue = queue.Queue()  # Queue to store commands

def get_live_chat_messages(youtube, live_chat_id):
    global last_processed_time
    try:
        response = youtube.liveChatMessages().list(
            liveChatId=live_chat_id,
            part='snippet,authorDetails',
        ).execute()

        print(f'Number of messages: {len(response["items"])}')

        for item in response['items']:
            message_time = datetime.datetime.fromisoformat(item['snippet']['publishedAt'].replace("Z", "+00:00"))
            print(f'Last processed time: {last_processed_time}')

            if last_processed_time is None or message_time > last_processed_time:
                message = item['snippet']['displayMessage']
                author = item['authorDetails']['displayName']
                print(f'{author}: {message}')

                if message.startswith('!heads') or message.startswith('!tails'):
                    command_queue.put((message, author))

                    # Update the last processed time
                    last_processed_time = message_time

    except googleapiclient.errors.HttpError as e:
        print(f'An error occurred: {e}')
        time.sleep(2)
    except Exception as e:
        print(f'An unexpected error occurred: {e}')
        time.sleep(2)

def process_commands():
    while True:
        try:
            command, username = command_queue.get()
            print(f'Processing command: {command}')
            handle_command(command, username)
            command_queue.task_done()
            time.sleep(3)
        except Exception as e:
            print(f'An error occurred while processing command: {e}')

def handle_command(command, username):
    choice = command.lstrip('!')
    url = 'http://localhost:8000/flip'
    data = {'choice': choice, 'username': username}
    response = requests.post(url, json=data)
    print(response.json())

def main():
    global last_processed_time
    os.environ['OAUTHLIB_INSECURE_TRANSPORT'] = '1'

    api_service_name = 'youtube'
    api_version = 'v3'
    client_secrets_file = 'xxx.json'

    flow = google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file(
        client_secrets_file,
        scopes=['https://www.googleapis.com/auth/youtube.force-ssl']
    )
    credentials = flow.run_local_server(port=0)

    youtube = googleapiclient.discovery.build(
        api_service_name, api_version, credentials=credentials)

    print('Connection established')

    request = None
    response = None
    while response is None:
        try:
            request = youtube.liveBroadcasts().list(
                part='snippet',
                broadcastStatus='active'
            )
            response = request.execute()
            print(response)
        except googleapiclient.errors.HttpError as e:
            print(f'An error occurred: {e}')
            response = None
            time.sleep(20)
        except Exception as e:
            print(f'An unexpected error occurred: {e}')
            response = None
            time.sleep(20)

    live_chat_id = response['items'][0]['snippet']['liveChatId']

    # Initialize the last processed time to now (offset-aware)
    last_processed_time = datetime.datetime.now(datetime.timezone.utc)

    # Start the command processing thread
    threading.Thread(target=process_commands, daemon=True).start()

    # Poll for chat messages
    while True:
        get_live_chat_messages(youtube, live_chat_id)
        time.sleep(13)

if __name__ == '__main__':
    main()
