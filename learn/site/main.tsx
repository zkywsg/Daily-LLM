import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import Website from "./website";
import "./design/paper.theme.css";
import "./site.theme.css";
import "./growth.css";

const compactQuery = window.matchMedia("(max-width: 960px)");
const readHash = () => location.hash.replace(/^#/, "").trim();

function App() {
  const [routeHash, setRouteHash] = useState(readHash);
  const [mobile, setMobile] = useState(compactQuery.matches);
  const [viewer, setViewer] = useState(false);

  useEffect(() => {
    const onHash = () => {
      setViewer(false);
      setRouteHash(readHash());
    };
    const onResize = () => setMobile(compactQuery.matches);
    window.addEventListener("hashchange", onHash);
    compactQuery.addEventListener("change", onResize);
    return () => {
      window.removeEventListener("hashchange", onHash);
      compactQuery.removeEventListener("change", onResize);
    };
  }, []);

  useEffect(() => {
    if (!mobile || viewer) window.scrollTo(0, 0);
  }, [routeHash, viewer, mobile]);

  return (
    <>
      {viewer && (
        <button type="button" className="backFromX" onClick={() => setViewer(false)}>
          ← 返回时间线
        </button>
      )}
      <Website
        mobile={mobile}
        viewer={viewer}
        routeHash={routeHash}
        openX={() => setViewer(true)}
      />
    </>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
