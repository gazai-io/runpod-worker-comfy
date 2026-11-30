import random
import threading
import traceback
import runpod
from runpod.serverless.utils import rp_upload
import json
import urllib.request
import urllib.error
import boto3
import time
import os
import requests
import base64
from io import BytesIO
from PIL import Image
from typing import Optional, Tuple
import uuid
import tempfile

import websocket


# Time to wait between API check attempts in milliseconds
COMFY_API_AVAILABLE_INTERVAL_MS = int(os.environ.get("COMFY_API_AVAILABLE_INTERVAL_MS", 50))
# Maximum number of API check attempts
COMFY_API_AVAILABLE_MAX_RETRIES = int(os.environ.get("COMFY_API_AVAILABLE_MAX_RETRIES", 500))
# Time to wait between poll attempts in milliseconds
COMFY_POLLING_TIMEOUT_MS = int(os.environ.get("COMFY_POLLING_TIMEOUT_MS", 1200000))
COMFY_POLLING_INTERVAL_MS = int(os.environ.get("COMFY_POLLING_INTERVAL_MS", 100))
# Host where ComfyUI is running
COMFY_HOST = "127.0.0.1:8188"
# Enforce a clean state after each job is done
# see https://docs.runpod.io/docs/handler-additional-controls#refresh-worker
REFRESH_WORKER = os.environ.get("REFRESH_WORKER", "false").lower() == "true"


def validate_input(job_input):
    """
    Validates the input for the handler function.

    Args:
        job_input (dict): The input data to validate.

    Returns:
        tuple: A tuple containing the validated data and an error message, if any.
               The structure is (validated_data, error_message).
    """
    # Validate if job_input is provided
    if job_input is None:
        return None, "Please provide input"

    # Check if input is a string and try to parse it as JSON
    if isinstance(job_input, str):
        try:
            job_input = json.loads(job_input)
        except json.JSONDecodeError:
            return None, "Invalid JSON format in input"

    # Validate 'workflow' in input
    workflow = job_input.get("workflow")
    if workflow is None:
        return None, "Missing 'workflow' parameter"

    # Validate 'images' in input, if provided
    images = job_input.get("images")
    if images is not None:
        if not isinstance(images, list) or not all(
            "name" in image and "image" in image for image in images
        ):
            return (
                None,
                "'images' must be a list of objects with 'name' and 'image' keys",
            )

    # Return validated data and no error
    return {"workflow": workflow, "images": images, "download_file_names": job_input.get("download_file_names", [])}, None


def check_server(url, retries=500, delay=50):
    """
    Check if a server is reachable via HTTP GET request

    Args:
    - url (str): The URL to check
    - retries (int, optional): The number of times to attempt connecting to the server. Default is 50
    - delay (int, optional): The time in milliseconds to wait between retries. Default is 500

    Returns:
    bool: True if the server is reachable within the given number of retries, otherwise False
    """

    for i in range(retries):
        try:
            response = requests.get(url, timeout=delay / 1000)

            # If the response status code is 200, the server is up and running
            if response.status_code == 200:
                print(f"runpod-worker-comfy - API is reachable")
                return True
        except requests.RequestException as e:
            # If an exception occurs, the server may not be ready
            print(f"runpod-worker-comfy - API not reachable yet (attempt {i + 1}/{retries})")
            pass

        # Wait for the specified delay before retrying
        time.sleep(delay / 1000)

    print(
        f"runpod-worker-comfy - Failed to connect to server at {url} after {retries} attempts."
    )
    return False


def upload_images_confy(name, image_data, retries=20, delay=100) -> Tuple[bool, str]:
    blob = base64.b64decode(image_data)

    # POST request to upload the image
    for i in range(retries):
        # 每次重試都重新建立 BytesIO，避免 stream position 在上一次讀取後停在末尾導致上傳空資料
        files = {
            "image": (name, BytesIO(blob), "image/png"),
            "overwrite": (None, "true"),
        }
        try:
            response = requests.post(f"http://{COMFY_HOST}/upload/image", files=files)
        except requests.exceptions.ConnectionError as e:
            # ComfyUI 尚未啟動或連線被拒（Connection refused），屬於暫時性問題，繼續重試
            print(f"Error uploading {name}: connection refused (attempt {i + 1}/{retries})")
            time.sleep(delay / 1000)
            continue
        except requests.exceptions.RequestException as e:
            # 其他網路層問題（timeout 等），同樣重試
            print(f"Error uploading {name}: {str(e)} (attempt {i + 1}/{retries})")
            time.sleep(delay / 1000)
            continue

        if response.status_code == 200:
            return True, f"Successfully uploaded {name}"
        else:
            print(f"Error uploading {name}: {response.text} (attempt {i + 1}/{retries})")
            time.sleep(delay / 1000)
    return False, f"Error uploading {name} after {retries} attempts"

def upload_images(images):
    """
    Upload a list of base64 encoded images to the ComfyUI server using the /upload/image endpoint.

    Args:
        images (list): A list of dictionaries, each containing the 'name' of the image and the 'image' as a base64 encoded string.
        server_address (str): The address of the ComfyUI server.

    Returns:
        list: A list of responses from the server for each image upload.
    """
    if not images:
        return {"status": "success", "message": "No images to upload", "details": []}

    responses = []
    upload_errors = []

    print(f"runpod-worker-comfy - image(s) upload")

    for image in images:
        name = image["name"]
        image_data = image["image"]
        success, message = upload_images_confy(name, image_data)
        if success:
            responses.append(message)
        else:
            upload_errors.append(message)

    if upload_errors:
        print(f"runpod-worker-comfy - image(s) upload with errors")
        return {
            "status": "error",
            "message": "Some images failed to upload",
            "details": upload_errors,
        }

    print(f"runpod-worker-comfy - image(s) upload complete")
    return {
        "status": "success",
        "message": "All images uploaded successfully",
        "details": responses,
    }

def queue_workflow(workflow, client_id=None):
    """
    Queue a workflow to be processed by ComfyUI

    Args:
        workflow (dict): A dictionary containing the workflow to be processed

    Returns:
        dict: The JSON response from ComfyUI after processing the workflow
    """

    # The top level element "prompt" is required by ComfyUI
    data = {"prompt": workflow}
    if client_id is not None:
        data["client_id"] = client_id
    data = json.dumps(data).encode("utf-8")

    retries = 0
    while retries < COMFY_API_AVAILABLE_MAX_RETRIES:
        try:
            req = urllib.request.Request(f"http://{COMFY_HOST}/prompt", data=data)
            return json.loads(urllib.request.urlopen(req).read())
        except urllib.error.HTTPError as e:
            # HTTPError 代表 ComfyUI 有回應，但回傳了錯誤狀態碼。
            # 4xx（如 400）= 客戶端問題（workflow 參數錯誤、LoRA 不存在等），
            #   重試不會改變結果，直接拋出。
            # 5xx（如 500）= ComfyUI 伺服器端問題（崩潰、記憶體不足等），
            #   目前也不重試，直接拋出讓上層處理。
            # 注意：若 ComfyUI 根本沒在跑，不會進到這裡，
            #   而是丟 URLError（TCP 連線被拒），由下方的 except 重試。
            try:
                body = json.loads(e.read().decode("utf-8"))
            except Exception:
                body = {}
            raise Exception(f"Error queuing workflow: HTTP {e.code} {e.reason} - {body}") from e
        except (urllib.error.URLError, OSError) as e:
            # URLError / OSError 代表網路層問題（ComfyUI 尚未啟動、連線中斷等），
            # 這類問題可能是暫時性的，值得重試。
            print(f"Error queuing workflow: {str(e)}. Retrying...")
            time.sleep(COMFY_API_AVAILABLE_INTERVAL_MS / 1000)
            retries += 1

    raise Exception("Max retries reached while queuing workflow")

def get_history(prompt_id):
    """
    Retrieve the history of a given prompt using its ID

    Args:
        prompt_id (str): The ID of the prompt whose history is to be retrieved

    Returns:
        dict: The history of the prompt, containing all the processing steps and results
    """
    with urllib.request.urlopen(f"http://{COMFY_HOST}/history/{prompt_id}") as response:
        return json.loads(response.read())

def base64_encode(file_path):
    """
    Returns base64 encoded file.

    Args:
        file_path (str): The path to the file

    Returns:
        str: The base64 encoded file
    """
    with open(file_path, "rb") as file:
        encoded_string = base64.b64encode(file.read()).decode("utf-8")
        return f"{encoded_string}"

def base64_encode_jpeg(img_path):
    # Open the PNG image
    with Image.open(img_path) as img:
        # Convert the image to JPEG format
        with BytesIO() as output:
            img = img.convert("RGB")  # Convert to RGB mode
            img.save(output, format="JPEG", quality=85)  # Adjust quality as needed
            jpeg_data = output.getvalue()

            # Encode the JPEG image to base64
            encoded_string = base64.b64encode(jpeg_data).decode("utf-8")
            return f"{encoded_string}"

def runpod_upload_image(
    job_id,
    image_location,
    result_index=0,
    results_list=None,
    bucket_name: Optional[str] = None,
):  # pylint: disable=line-too-long # pragma: no cover
    """
    Upload a single file to bucket storage.
    """
    image_name = str(uuid.uuid4())[:8]
    boto_client, _ = rp_upload.get_boto_client()
    file_extension = os.path.splitext(image_location)[1]
    if file_extension.lower() == ".txt":
        content_type = "text/plain; charset=utf-8"
    else:
        content_type = "image/" + file_extension.lstrip(".")

    with open(image_location, "rb") as input_file:
        output = input_file.read()

    print(f"runpod-worker-comfy - file size of {image_location}: {len(output)} bytes")

    if boto_client is None:
        # Save the output to a file
        print("No bucket endpoint set, saving to disk folder 'simulated_uploaded'")
        print("If this is a live endpoint, please reference the following:")
        print(
            "https://github.com/runpod/runpod-python/blob/main/docs/serverless/utils/rp_upload.md"
        )  # pylint: disable=line-too-long

        os.makedirs("simulated_uploaded", exist_ok=True)
        sim_upload_location = f"simulated_uploaded/{image_name}{file_extension}"

        with open(sim_upload_location, "wb") as file_output:
            file_output.write(output)

        if results_list is not None:
            results_list[result_index] = sim_upload_location

        return sim_upload_location, f"simulated_uploaded/{image_name}{file_extension}"

    bucket = bucket_name if bucket_name else time.strftime("%m-%y")
    boto_client.put_object(
        Bucket=f"{bucket}",
        Key=f"{job_id}/{image_name}{file_extension}",
        Body=output,
        ContentType=content_type,
    )

    presigned_url = boto_client.generate_presigned_url(
        "get_object",
        Params={"Bucket": f"{bucket}", "Key": f"{job_id}/{image_name}{file_extension}"},
        ExpiresIn=604800,
    )

    if results_list is not None:
        results_list[result_index] = presigned_url

    return presigned_url, f"{bucket}/{job_id}/{image_name}{file_extension}"

# Text extensions written by installed Save/Output text nodes
# (ComfyUI core SaveText, WAS "Save Text File", SaveText|pysssss, SaveStringKJ).
TEXT_OUTPUT_EXTENSIONS = (
    ".txt",
    ".caption",
    ".json",
    ".yaml",
    ".yml",
    ".md",
    ".csv",
    ".tsv",
    ".xml",
    ".log",
    ".ini",
    ".toml",
)

# class_type values of genuine save/output text nodes installed on this worker.
# Preview/display/debug nodes such as PreviewAny and ShowText|pysssss are excluded.
SAVE_TEXT_NODE_CLASS_TYPES = {
    "SaveText",  # ComfyUI core (comfy_extras/nodes_text.py, node_id SaveText)
    "Save Text File",  # WAS Node Suite (schema node_id)
    "SaveTextFile",  # WAS class-name alias
    "SaveText|pysssss",  # ComfyUI-Custom-Scripts
    "SaveStringKJ",  # ComfyUI-KJNodes
}


def _text_output_extension(filename):
    """Return the matching text extension for a filename, or None."""
    name = os.path.basename(str(filename or "")).lower()
    for ext in TEXT_OUTPUT_EXTENSIONS:
        if name.endswith(ext):
            return ext
    return None


def _is_text_output_file_item(item):
    """True if a ComfyUI history file item is a genuine output-folder text file."""
    if not isinstance(item, dict) or "filename" not in item:
        return False
    if _text_output_extension(item.get("filename")) is None:
        return False
    return item.get("type") == "output"


def _is_text_file_item(item):
    """True if a history file item is a text file (output or preview/temp)."""
    return isinstance(item, dict) and "filename" in item and _text_output_extension(item.get("filename")) is not None


def _workflow_class_type(workflow, node_id):
    """Return workflow[node_id].class_type, or None if it cannot be determined."""
    if not isinstance(workflow, dict):
        return None
    node = workflow.get(str(node_id))
    if not isinstance(node, dict):
        return None
    class_type = node.get("class_type")
    return class_type if isinstance(class_type, str) else None


def _is_save_text_node(workflow, node_id):
    """True if this node is an installed Save/Output text node."""
    class_type = _workflow_class_type(workflow, node_id)
    return class_type in SAVE_TEXT_NODE_CLASS_TYPES


def _read_text_output_file(rel_path, output_path):
    """Read a UTF-8 text file from the ComfyUI output folder, or None if missing."""
    local_path = os.path.join(output_path, rel_path)
    if not os.path.exists(local_path):
        print(f"runpod-worker-comfy - text output file does not exist: {local_path}")
        return None
    with open(local_path, "r", encoding="utf-8") as file_obj:
        return file_obj.read()


def process_output_images(outputs, job_id, download_file_names, return_format="url", workflow=None):
    """
    This function takes the "outputs" from image generation and the job ID,
    then determines the correct way to return the image, either as a direct URL
    to an AWS S3 bucket or as a base64 encoded string, depending on the
    environment configuration.

    Args:
        outputs (dict): A dictionary containing the outputs from image generation,
                        typically includes node IDs and their respective output data.
        job_id (str): The unique identifier for the job.
        workflow (dict, optional): The submitted ComfyUI API-format workflow. Used
                        only to identify genuine Save/Output text nodes by class_type.
                        Defaults to None so existing callers are unchanged.

    Returns:
        dict: A dictionary with the status ('success' or 'error') and the message,
              which is either the URL to the image in the AWS S3 bucket or a base64
              encoded string of the file. In case of error, the message details the issue.
              On success, 'message' contains all uploaded outputs: images, videos,
              and UTF-8 .txt files produced by genuine Save/Output text nodes.
              Preview/debug text nodes such as PreviewAny and ShowText are not included.

    The function works as follows:
    - It first determines the output path for the images from an environment variable,
      defaulting to "/comfyui/output" if not set.
    - It then iterates through the outputs to find the filenames of the generated images.
    - After confirming the existence of the image in the output folder, it checks if the
      AWS S3 bucket is configured via the BUCKET_ENDPOINT_URL environment variable.
    - If AWS S3 is configured, it uploads the image to the bucket and returns the URL.
    - If AWS S3 is not configured, it encodes the image in base64 and returns the string.
    - If the image file does not exist in the output folder, it returns an error status
      with a message indicating the missing image file.
    - Text is collected only from genuine Save/Output text nodes (by class_type) or
      from history file items whose filename has a text extension and type == "output".
      Each collected text string is then written as a UTF-8 .txt file and
      placed in 'message' through the same S3 / base64 path as images and videos.
    """

    # The path where ComfyUI stores the generated images
    COMFY_OUTPUT_PATH = os.environ.get("COMFY_OUTPUT_PATH", "/comfyui/output")
    COMFY_TEMP_PATH = os.environ.get("COMFY_TEMP_PATH", "/comfyui/temp")

    output_files = []
    text_outputs = []
    text_by_node = {}
    print(f"outputs: {outputs}")
    for node_id, node_output in outputs.items():
        node_id_str = str(node_id)
        collect_inline_text = _is_save_text_node(workflow, node_id_str)
        file_texts = []
        inline_texts = []
        for key, val in node_output.items():
            if not isinstance(val, list):
                continue
            for item in val:
                if isinstance(item, dict) and "filename" in item:
                    if _is_text_file_item(item):
                        # Never treat text files as image/video message items.
                        if _is_text_output_file_item(item):
                            rel_path = os.path.join(item.get("subfolder", ""), item["filename"])
                            content = _read_text_output_file(rel_path, COMFY_OUTPUT_PATH)
                            if content is not None:
                                file_texts.append(content)
                    else:
                        output_files.append(
                            os.path.join(item.get("subfolder", ""), item["filename"])
                        )
                elif (
                    collect_inline_text
                    and key in ("text", "string", "strings")
                    and isinstance(item, str)
                ):
                    inline_texts.append(item)

        # Prefer written output-file contents when present (core SaveText
        # reports both a file and ui text). Fall back to inline text from
        # save/output text nodes such as WAS "Save Text File".
        collected = file_texts if file_texts else inline_texts
        if collected:
            text_outputs.extend(collected)
            text_by_node.setdefault(node_id_str, []).extend(collected)

    print(f"runpod-worker-comfy - image generation is done output_files: {output_files}")
    print(f"runpod-worker-comfy - collected text outputs: {text_by_node}")

    message = []
    for output_image in output_files:
        # expected image output folder
        local_image_path = f"{COMFY_OUTPUT_PATH}/{output_image}"
        local_temp_image_path = f"{COMFY_TEMP_PATH}/{output_image}"

        print(f"runpod-worker-comfy - {local_image_path}")

        # The image is in the output folder
        if os.path.exists(local_image_path):
            final_url_path = local_image_path
        elif os.path.exists(local_temp_image_path):
            final_url_path = local_temp_image_path
        else:
            print("runpod-worker-comfy - the image does not exist in the output folder")
            return {
                "status": "error",
                "success": False,
                "error": f"the image does not exist in the specified output folder: {local_image_path}",
            }
        if return_format == "url" and os.environ.get("BUCKET_ENDPOINT_URL", False):
            # URL to image in AWS S3
            image, obj_key = runpod_upload_image(job_id, final_url_path, bucket_name="runpod-temp")
            print(
                "runpod-worker-comfy - the image was generated and uploaded to AWS S3"
            )
            message.append({"url": image, "obj_key": obj_key})
        else:
            # base64 image
            image = base64_encode(final_url_path)
            # image = base64_encode_jpeg(final_url_path)
            print(
                "runpod-worker-comfy - the image was generated and converted to base64"
            )

            message.append(image)

    for text_content in text_outputs:
        tmp_file = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=".txt",
                delete=False,
            ) as handle:
                handle.write(text_content)
                tmp_file = handle.name
            if return_format == "url" and os.environ.get("BUCKET_ENDPOINT_URL", False):
                url, obj_key = runpod_upload_image(
                    job_id, tmp_file, bucket_name="runpod-temp"
                )
                print("runpod-worker-comfy - text output uploaded to AWS S3")
                message.append({"url": url, "obj_key": obj_key})
            else:
                encoded = base64_encode(tmp_file)
                print(
                    "runpod-worker-comfy - text output converted to base64"
                )
                message.append(encoded)
        finally:
            if tmp_file and os.path.exists(tmp_file):
                os.remove(tmp_file)

    download_files = []
    for file_name in download_file_names:
        local_file_path = f"{COMFY_OUTPUT_PATH}/{file_name}"
        download_files.append(base64_encode(local_file_path))

    return {
        "status": "success",
        "success": True,
        "message": message,
        "download_files": download_files,
    }

def retry_loop(func, retrys=3, timeout=10, wait_time=2, *args, **kwargs):
    fail_messages = []
    for attempt in range(retrys):
        try:
            result = func(*args, **kwargs)
            return result
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            fail_messages.append(str(e))
            if attempt == retrys - 1:
                raise Exception(f"Failed after {retrys} retries (per-call timeout={timeout}s). Last error: {str(e)}")
            time.sleep(wait_time)  # Wait before retrying

def downlaod_image_from_url(image_url, retrys=3, timeout=10):
    """
    Download an image from a given URL and return it as a PIL Image object.

    Args:
        image_url (str): The URL of the image to download.
    Returns:
        base64 encoded string of the image.
    """
    def download():
        response = requests.get(image_url, timeout=timeout)
        response.raise_for_status()  # Raise an error for bad status codes
        return response.content

    data = retry_loop(download, retrys=retrys, timeout=timeout)  
    return base64.b64encode(data).decode('utf-8')

def download_image_from_s3(s3_obj, retrys=3, timeout=10, temp_file_dir="/s3_tmp"):
    """
    Download an image from S3 using a presigned URL and return it as a PIL Image object.

    Args:
        obj_key (str): The S3 object key of the image to download.
    Returns:
        base64 encoded string of the image.
    """
    bucket_name, object_key = s3_obj.get("bucket_name", None), s3_obj.get("object_key", None)
    if not bucket_name or not object_key:
        raise Exception("Invalid S3 object information provided. bucket_name or object_key is missing")
    os.makedirs(temp_file_dir, exist_ok=True)

    def download():
        s3_client = boto3.client('s3')
        response = s3_client.get_object(Bucket=bucket_name, Key=object_key)
        return response['Body'].read()
    data = retry_loop(download, retrys=retrys, timeout=timeout)    
    return base64.b64encode(data).decode('utf-8')

def download_images(images):
    new_images = []
    if images is not None:
        for image in images:
            image_type = image.get("type", "base64")
            if image_type == "url":
                image_base64 = downlaod_image_from_url(image["image"])
                new_images.append({
                    "name": image["name"],
                    "image": image_base64,
                })
            elif image_type == "base64":
                new_images.append({
                    "name": image["name"],
                    "image": image["image"],
                })
            elif image_type == "s3":
                image_base64 = download_image_from_s3(image["image"])
                new_images.append({
                    "name": image["name"],
                    "image": image_base64,
                })
            else:
                raise ValueError(f"Unsupported image type: {image_type} in image filename {image['name']}")

    return new_images

def save_base64_image_to_file(image_base64, file_path):
    """
    Save a base64 encoded image to a file.

    Args:
        image_base64 (str): The base64 encoded image string.
        file_path (str): The path where the image will be saved.
    """
    image_data = base64.b64decode(image_base64)
    with open(file_path, "wb") as file:
        file.write(image_data)

def websocket_receiver(ws):
    try:
        out = ws.recv()  # 接收一個消息
        out_data = json.loads(out)
        out_type = out_data.get("type", "")
        if out_type in ["progress_state"]:
            return out_data
    except websocket.WebSocketConnectionClosedException:
        print("WebSocket connection closed in receiver thread.")
    except websocket.WebSocketTimeoutException:
        # 超時時不break，而是繼續循環（持續接收）
        pass
    except Exception as e:
        traceback.print_exc()  # 改用print_exc來打印堆棧
        print(f"WebSocket error: {str(e)}")
    return None
def websocket_connector(client_id, max_retries=1, interval_ms=100):
    ws = websocket.WebSocket()
    retries = 0
    while retries < max_retries:
        try:
            ws.connect("ws://{}/ws?clientId={}".format(COMFY_HOST, client_id))
            ws.settimeout(0.1)
            return ws
        except Exception as e:
            print(f"Error connecting to WebSocket: {str(e)}. Retrying...")
            time.sleep(interval_ms / 1000)
            retries += 1
    raise Exception("Max retries reached while connecting to WebSocket")


def queue_comfyui(images, workflow):
    # Make sure that the ComfyUI API is available
    check_server(
        f"http://{COMFY_HOST}",
        COMFY_API_AVAILABLE_MAX_RETRIES,
        COMFY_API_AVAILABLE_INTERVAL_MS,
    )

    # Upload images if they exist
    upload_result = upload_images(images)

    if upload_result["status"] == "error":
        yield {"success": False, "error": upload_result}
        return
    
    # create websocket client id
    client_id=str(uuid.uuid4())
    # Queue the workflow
    try:
        queued_workflow = queue_workflow(workflow, client_id=client_id)
        prompt_id = queued_workflow["prompt_id"]
        print(f"runpod-worker-comfy - queued workflow with ID {prompt_id}")
    except Exception as e:
        yield {"success": False, "error": f"Error queuing workflow: {str(e)}"}
        return
    
    # start websocket receiver thread
    # receiver_thread = threading.Thread(target=websocket_receiver, args=(ws,), daemon=True)
    # receiver_thread.start()

    # Poll for completion
    print(f"runpod-worker-comfy - wait until image generation is complete")
    start_time = time.time()
    ws = None
    try:
        while time.time() - start_time < COMFY_POLLING_TIMEOUT_MS / 1000:
            # 避免進度條影響結束判斷 ws 採有連上就接收 沒有就繼續執行結束判斷
            if ws is None:
                try:
                    ws = websocket_connector(client_id)
                except Exception as e:
                    ws = None
                    print(f"Error reconnecting to WebSocket: {str(e)}. Retrying...")
            if ws is not None:
                out_data = websocket_receiver(ws)
                if out_data:
                    out_type = out_data.get("type", "")
                    if out_type in ["progress_state"]: # 解析進度資料並回傳
                        total_nodes = len(workflow)
                        completed_nodes = [node_id for node_id in out_data["data"]["nodes"] if out_data["data"]["nodes"][node_id].get("state") == "finished"]
                        running_nodes = [node_id for node_id in out_data["data"]["nodes"] if out_data["data"]["nodes"][node_id].get("state") == "running"]
                        running_nodes_maxs = [out_data["data"]["nodes"][node_id].get("max", 1) for node_id in running_nodes]
                        running_nodes_values = [out_data["data"]["nodes"][node_id].get("value", 0) for node_id in running_nodes]
                        yield {"message": {
                            "raw": out_data, 
                            "progress_1_value": len(completed_nodes),
                            "progress_1_max": total_nodes, 
                            "progress_2_value": sum(running_nodes_values) if len(running_nodes) > 0 else 0,
                            "progress_2_max": sum(running_nodes_maxs) if len(running_nodes) > 0 else 1,
                        }}

            # Exit the loop if we have found the history
            history = get_history(prompt_id)
            is_finished = False
            if prompt_id in history and history[prompt_id].get("status") and history[prompt_id].get("status").get("messages"):
                for message in history[prompt_id]["status"]["messages"]:
                    if not (isinstance(message, list) and len(message) == 2 and isinstance(message[1], dict)):
                        continue
                    msg_type, msg_data = message[0], message[1]
                    if msg_type == "execution_success" and msg_data.get("prompt_id") == prompt_id:
                        is_finished = True
                        print(f"runpod-worker-comfy - image generation is complete for workflow with ID {prompt_id}")
                        yield {"success": True, "outputs": history[prompt_id].get("outputs")}
                        break
                    if msg_type == "execution_error" and msg_data.get("prompt_id") == prompt_id:
                        is_finished = True
                        node_id = msg_data.get("node_id", "unknown")
                        node_type = msg_data.get("node_type", "unknown")
                        exception_message = msg_data.get("exception_message", "Unknown error")
                        exception_type = msg_data.get("exception_type", "Exception")
                        print(f"runpod-worker-comfy - error in node {node_id} of type {node_type}: {exception_type} - {exception_message}")
                        yield {
                            "success": False, 
                            "error": exception_message,
                            "error_type": exception_type,
                            "error_node_id": node_id,
                        }
                        break
            
            if is_finished:
                break
            
            # Wait before trying again
            # time.sleep(COMFY_POLLING_INTERVAL_MS / 1000)
        else:
            yield {
                "success": False,
                "error": "Max retries reached while waiting for image generation"
            }
    except Exception as e:
        stack_string = traceback.format_exc()
        print(f"Error waiting for image generation: {str(e)}\n{stack_string}")
        yield {"success": False, "error": f"Error waiting for image generation: {str(e)}"}

    # Close the websocket connection
    if ws is not None:
        ws.close()

def handler(job):
    """
    The main function that handles a job of generating an image.

    This function validates the input, sends a prompt to ComfyUI for processing,
    polls ComfyUI for result, and retrieves generated images.

    Args:
        job (dict): A dictionary containing job details and input parameters.

    Returns:
        dict: A dictionary containing either an error message or a success status with generated images.
    """
    job_input = job["input"]
    return_format = job_input.get("return_format", "url")

    # Make sure that the input is valid
    validated_data, error_message = validate_input(job_input)
    if error_message:
        return {"error": error_message}

    # Extract validated data
    workflow = validated_data["workflow"]
    images = validated_data.get("images")
    download_file_names = validated_data.get("download_file_names") or []

    # preview workflow
    print(f"runpod-worker-comfy - workflow:")
    print(workflow)

    # donload images
    new_images = download_images(images)

    # Queue the workflow and poll for completion
    progress_generator = queue_comfyui(new_images, workflow)
    progress = {}
    for progress in progress_generator:
        if "success" in progress and not progress["success"]:
            return {"error": progress["error"], "status": "error"}
        elif "success" in progress and progress["success"]:
            break
        elif "message" in progress:
            # print(f"progress: {progress}")
            runpod.serverless.progress_update(job, progress)

    # Get the generated image and return it as URL in an AWS bucket or as base64
    images_result = process_output_images(progress.get("outputs", {}), job["id"], download_file_names, return_format=return_format, workflow=workflow)

    result = {**images_result, "refresh_worker": REFRESH_WORKER}
    # print(f"output result: {result}")
    return result


# Start the handler only if this script is run directly
if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
