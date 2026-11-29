import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { DataProvider } from "./data";
import { TooltipProvider } from "./tooltip";
import Layout from "./Layout";
import Home from "./pages/Home";
import ExperimentPage from "./pages/Experiment";
import "./styles.css";

// GitHub Pages serves 404.html (a copy of index.html) for unknown paths, so deep links
// such as /<repo>/experiments/A9 also open the app.
createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter basename={import.meta.env.BASE_URL.replace(/\/$/, "")}>
      <DataProvider>
        <TooltipProvider>
          <Routes>
            <Route element={<Layout />}>
              <Route index element={<Home />} />
              <Route path="experiments/:id" element={<ExperimentPage />} />
              <Route path="*" element={<Home />} />
            </Route>
          </Routes>
        </TooltipProvider>
      </DataProvider>
    </BrowserRouter>
  </StrictMode>,
);
