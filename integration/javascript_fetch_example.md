# Web (JavaScript) – Call the `/predict` API

```js
async function predict(serverBaseUrl, fileInput) {
  const form = new FormData();
  form.append("file", fileInput.files[0]);

  const res = await fetch(`${serverBaseUrl}/predict`, {
    method: "POST",
    body: form,
  });

  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  return await res.json(); // { detections: [...], image: { width, height } }
}
```
