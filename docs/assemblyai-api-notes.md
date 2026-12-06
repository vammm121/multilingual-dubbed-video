# AssemblyAI integration notes

Verified against official AssemblyAI documentation:

- Submit transcript: https://www.assemblyai.com/docs/pre-recorded-audio/api-reference/transcripts/submit
- Timestamped transcript guide: https://www.assemblyai.com/docs/guides/timestamped-transcripts
- Authentication uses the `Authorization` header with the API key.
- Pre-recorded flow: upload audio to `/v2/upload`, submit `/v2/transcript` with the returned `upload_url`, then poll `/v2/transcript/{id}` until `status` is `completed` or `error`.
- `speaker_labels: true` returns `utterances`, whose `start` and `end` timestamps are milliseconds; word timestamps are also available in `words`.
- VideoDubber sends the extracted audio track only for cloud STT; the original video file is not uploaded.
