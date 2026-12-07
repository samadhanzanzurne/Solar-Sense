import { useCallback, useEffect, useRef, useState } from "react";
import { fetchCurrentConditions } from "../api/weather";

export const PRESETS = [
  { id: "delhi", label: "New Delhi", lat: 28.61, lon: 77.2 },
  { id: "mumbai", label: "Mumbai", lat: 19.07, lon: 72.87 },
  { id: "bengaluru", label: "Bengaluru", lat: 12.97, lon: 77.59 },
  { id: "hyderabad", label: "Hyderabad", lat: 17.38, lon: 78.48 },
  { id: "chennai", label: "Chennai", lat: 13.08, lon: 80.27 },
];

const STORAGE_KEY = "solarsense-location";

function loadStored() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const p = JSON.parse(raw);
      if (p && typeof p.lat === "number" && typeof p.lon === "number") {
        return { id: p.id || "saved", label: p.label || "Saved site", lat: p.lat, lon: p.lon };
      }
    }
  } catch {
    /* private mode etc. — fall through to default */
  }
  return PRESETS[0];
}

// Live site conditions with persisted location + 5-min auto refresh.
export function useLiveConditions() {
  const [location, setLocationState] = useState(loadStored);
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [geoLoading, setGeoLoading] = useState(false);
  const timer = useRef(0);

  const load = useCallback(async (loc) => {
    setLoading(true);
    setError("");
    try {
      setData(await fetchCurrentConditions(loc.lat, loc.lon));
    } catch (e) {
      setError(e?.name === "AbortError" ? "Live feed timed out" : e.message || "Live feed unreachable");
    } finally {
      setLoading(false);
    }
  }, []);

  const setLocation = useCallback((loc) => {
    setLocationState(loc);
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(loc));
    } catch {
      /* ignore */
    }
  }, []);

  const useMyLocation = useCallback(() => {
    if (!navigator.geolocation) {
      setError("Geolocation is not supported here");
      return;
    }
    setGeoLoading(true);
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        setGeoLoading(false);
        setLocation({
          id: "me",
          label: "My location",
          lat: +pos.coords.latitude.toFixed(3),
          lon: +pos.coords.longitude.toFixed(3),
        });
      },
      () => {
        setGeoLoading(false);
        setError("Location permission denied — pick a city instead");
      },
      { timeout: 8000 }
    );
  }, [setLocation]);

  useEffect(() => {
    load(location);
    clearInterval(timer.current);
    timer.current = setInterval(() => load(location), 5 * 60 * 1000);
    return () => clearInterval(timer.current);
  }, [location, load]);

  return {
    location,
    setLocation,
    useMyLocation,
    geoLoading,
    data,
    loading,
    error,
    refresh: () => load(location),
  };
}
