const BACKUP = 'https://y2t-models.pawlenartowicz.pl';

/** The bucket has the paths of Hugging Face, and those of jsDelivr without the `/npm` at the start. */
const backupAddress = (url) => BACKUP + new URL(url).pathname.replace(/^\/npm\//, '/');

/**
 * `fetch` for files on Hugging Face and jsDelivr. A file that does not come from there is requested from the backup. If a download
 * breaks partway, the backup sends the file again and the bytes that have already arrived are skipped.
 */
export async function fetchWithBackup(url, options, fetch = globalThis.fetch) {
  /** The file from the backup, or null. */
  const askBackup = async () => {
    options?.signal?.throwIfAborted();
    const response = await fetch(backupAddress(url), options).catch(() => null);
    return response?.ok ? response : null;
  };

  let response;
  try {
    response = await fetch(url, options);
  } catch (error) {
    const backup = await askBackup();
    if (backup) return backup;
    throw error;
  }
  if (!response.ok) return (await askBackup()) ?? response;
  const { status, statusText, headers } = response;
  return new Response(passOn(response, askBackup), { status, statusText, headers });
}

function passOn(response, askBackup) {
  let reader = response.body.getReader();
  let passed = 0;
  let skip = 0;
  let broken = false;
  return new ReadableStream({
    async pull(controller) {
      while (true) {
        let piece;
        try {
          piece = await reader.read();
        } catch (error) {
          const backup = broken ? null : await askBackup();
          if (!backup) throw error;
          broken = true;
          reader = backup.body.getReader();
          skip = passed;
          continue;
        }
        if (piece.done) return controller.close();
        const fresh = piece.value.subarray(skip);
        skip -= piece.value.length - fresh.length;
        if (!fresh.length) continue;
        passed += fresh.length;
        return controller.enqueue(fresh);
      }
    },
    cancel: (reason) => reader.cancel(reason),
  });
}
