/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Base URL of the LyriX API server, e.g. https://api.example.com. Empty = same origin. */
  readonly VITE_API_URL?: string;
}
