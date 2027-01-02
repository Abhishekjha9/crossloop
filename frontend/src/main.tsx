import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import "./styles/theme.css";
import "./styles/nav.css";
import "./styles/hero.css";
import "./styles/dashboard.css";
import "./styles/grid.css";
import "./styles/play.css";
import "./styles/replay.css";
import "./styles/learning.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
