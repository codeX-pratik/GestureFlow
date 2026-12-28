import { useCallback, useEffect, useState } from "react";
import { checkHealth } from "../api/client";
import type { HealthResponse } from "../types/detection";

export type ServerState = "checking" | "online" | "no-models" | "offline";

export function useServerStatus() {
  const [state, setState] = useState<ServerState>("checking");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [message, setMessage] = useState<string>("");

  const probe = useCallback(async () => {
    setState("checking");
    try {
      const res = await checkHealth(undefined, 8000);
      setHealth(res);
      if (res.modelsLoaded) {
        setState("online");
        setMessage("Python API ready");
      } else {
        setState("no-models");
        setMessage("Python API online (models not loaded yet)");
      }
    } catch (err) {
      setHealth(null);
      setState("offline");
      setMessage(err instanceof Error ? err.message : "Backend waking up or unreachable");
    }
  }, []);

  useEffect(() => {
    void probe();
  }, [probe]);

  return { state, health, message, recheck: probe };
}
